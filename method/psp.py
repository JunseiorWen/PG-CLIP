"""Progressive Semantic Prompting (PSP)."""

from typing import List, Optional, OrderedDict, Union

import torch
from pkg_resources import packaging
from torch import nn
from torch.nn import functional as F

from .dataset_anomaly_detail_gpt import DatasetGPT
from .simple_tokenizer import SimpleTokenizer as _Tokenizer


# Prompt 1. Static semantic activation.
class StaticSemanticActivation(nn.Module):
    def __init__(self, fixed):
        super(StaticSemanticActivation, self).__init__()
        self.tokenizer = _Tokenizer()
        self.ensemble_text_features = {}
        self.prompt_normal = ['normal {}']
        self.prompt_abnormal = ['damaged {}']
        self.prompt_state = [self.prompt_normal, self.prompt_abnormal]
        self.positions = [
            "top left",
            "top",
            "top right",
            "left",
            "center",
            "right",
            "bottom left",
            "bottom",
            "bottom right",
        ]
        self.prompt_templates = ['{}.']
        self.fixed = fixed
        self.datasetgpt = DatasetGPT()

    def tokenize(self, texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[
        torch.IntTensor, torch.LongTensor]:
        if isinstance(texts, str):
            texts = [texts]

        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]
        all_tokens = [[sot_token] + self.tokenizer.encode(text) + [eot_token] for text in texts]
        if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token
                else:
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = torch.tensor(tokens)

        return result

    ## TODO: text layeer is not compitable with multiple batches...
    def forward(self, model, texts, device, aggregation, positions=None):
        text_feature_list = []

        for indx, text in enumerate(texts):

            if self.fixed:
                if self.ensemble_text_features.get(text) is None:
                    text_features = self.encode_text(model, text, device, aggregation, positions)
                    self.ensemble_text_features[text] = text_features
                else:
                    text_features = self.ensemble_text_features[text]
            else:
                text_features = self.encode_text(model, text, device, aggregation, positions)
                self.ensemble_text_features[text] = text_features

            text_feature_list.append(text_features)

        text_features = torch.stack(text_feature_list, dim=0)
        text_features = F.normalize(text_features, dim=1)

        return text_features

    def encode_text(self, model, text, device, aggregation, positions=None):
        text_features = []
        for i in range(len(self.prompt_state)):
            text = text.replace('-', ' ')
            prompted_state = [state.format(text) for state in self.prompt_state[i]]

            if i==1 and not aggregation:
                prompted_state_pos = [
                    status_i + " at " + position
                    for status_i in prompted_state
                    for position in self.positions
                ]
                prompted_state = prompted_state_pos

            elif i == 1 and aggregation:
                gpt_state = self.datasetgpt(text)
                prompted_state_new = [
                    gpt_status_i.format(status_i) + " at " + position
                    for status_i in prompted_state
                    for gpt_status_i in gpt_state
                    for position in self.positions
                ]

                prompted_state = prompted_state_new

            prompted_sentence = []
            for s in prompted_state:
                for template in self.prompt_templates:
                    prompted_sentence.append(template.format(s))
            prompted_sentence = self.tokenize(prompted_sentence, context_length=77).to(device)

            class_embeddings = model.encode_text(prompted_sentence)

            class_embeddings = class_embeddings/class_embeddings.norm(dim=-1, keepdim=True)

            if i==1:
                ab_position = []
                if positions != None:
                    ab_position = positions
                if len(ab_position) > 0:
                    tmp_abnormal_text_features = []
                    for ab_p in ab_position:
                        position_idx = self.positions.index(ab_p)
                        tmp_abnormal_text_features.append(class_embeddings[position_idx::9])
                    class_embeddings = torch.cat(tmp_abnormal_text_features, dim=0)

            class_embedding = class_embeddings.mean(dim=0)
            class_embedding = class_embedding/class_embedding.norm()
            text_features.append(class_embedding)

        text_features = torch.stack(text_features, dim=1)

        return text_features


# Prompt 2. Fine-grained semantic calibration.
class FineGrainedSemanticCalibration(nn.Module):
    def __init__(self, dim, n_ctx_normal, n_ctx_abnormal, num_abnormal, model, device):
        super(FineGrainedSemanticCalibration, self).__init__()
        self.tokenizer = _Tokenizer()
        vis_dim = dim
        ctx_dim = dim
        self.n_ctx_normal = n_ctx_normal
        self.n_ctx_abnormal = n_ctx_abnormal
        self.num_abnormal = num_abnormal
        self.vis_dim = dim
        self.k = 10

        # simplify all the classnames to only 'object'
        classnames = ["object"]
        self.n_cls = len(classnames)
        classnames = [name.replace("_", " ") for name in classnames]

        print("Initializing a generic context")
        ctx_vectors_normal = torch.empty(self.n_cls, 1, n_ctx_normal, ctx_dim)
        ctx_vectors_abnormal = torch.empty(self.n_cls, self.num_abnormal, n_ctx_abnormal, ctx_dim)

        nn.init.normal_(ctx_vectors_normal, std=0.02)
        self.prompt_pre_normal = " ".join(["N"] * n_ctx_normal)
        print(f'Initial normal context: "{self.prompt_pre_normal}", "Number of context words (tokens): {n_ctx_normal}"')

        nn.init.normal_(ctx_vectors_abnormal, std=0.02)
        self.prompt_pre_abnormal = " ".join(["A"] * n_ctx_abnormal)
        print(f'Initial abnormal context: "{self.prompt_pre_abnormal}", "Number of context words (tokens): {n_ctx_abnormal}"')

        self.ctx_normal = nn.Parameter(ctx_vectors_normal)
        self.ctx_abnormal = nn.Parameter(ctx_vectors_abnormal)

        self.meta_net = nn.Sequential(
            OrderedDict(
                [
                    ("linear1", nn.Linear(vis_dim * self.k, vis_dim * self.k // 16)),
                    ("relu", nn.ReLU(inplace=True)),
                    ("linear2", nn.Linear(vis_dim * self.k // 16, ctx_dim)),
                ]
            )
        )

        prompts_normal = [self.prompt_pre_normal + " " + name + "." for name in classnames]
        prompts_abnormal = [
            self.prompt_pre_normal + " " + self.prompt_pre_abnormal + " " + "damaged" + " " + name + "."
            for _ in range(self.num_abnormal) for name in classnames
        ]

        tokenized_prompts_normal = []
        tokenized_prompts_abnormal = []

        for p_normal in prompts_normal:
            tokenized_prompts_normal.append(self.tokenize(p_normal, context_length=77).to(device))
        for p_abnormal in prompts_abnormal:
            tokenized_prompts_abnormal.append(self.tokenize(p_abnormal, context_length=77).to(device))

        tokenized_prompts_normal = torch.cat(tokenized_prompts_normal)
        tokenized_prompts_abnormal = torch.cat(tokenized_prompts_abnormal)

        with torch.no_grad():
            cast_dtype = model.transformer.get_cast_dtype()
            embedding_normal = model.token_embedding(tokenized_prompts_normal).to(cast_dtype)
            embedding_abnormal = model.token_embedding(tokenized_prompts_abnormal).to(cast_dtype)
            n, l, d = embedding_normal.shape
            embedding_normal = embedding_normal.reshape(1, self.n_cls, l, d).permute(1, 0, 2, 3)
            embedding_abnormal = embedding_abnormal.reshape(self.num_abnormal, self.n_cls, l, d).permute(1, 0, 2, 3)

        self.register_buffer("token_prefix_normal", embedding_normal[:, :, :1, :].to(device))
        self.register_buffer("token_suffix_normal", embedding_normal[:, :, 1 + self.n_ctx_normal:, :].to(device))
        self.register_buffer("token_prefix_abnormal", embedding_abnormal[:, :, :1, :].to(device))
        self.register_buffer("token_suffix_abnormal", embedding_abnormal[:, :, 1 + self.n_ctx_normal + self.n_ctx_abnormal:, :].to(device))

        n, d = tokenized_prompts_normal.shape
        tokenized_prompts_normal = tokenized_prompts_normal.reshape(1, self.n_cls, d).permute(1, 0, 2)

        n, d = tokenized_prompts_abnormal.shape
        tokenized_prompts_abnormal = tokenized_prompts_abnormal.reshape(self.num_abnormal, self.n_cls, d).permute(1, 0, 2)

        self.register_buffer("tokenized_prompts_normal", tokenized_prompts_normal)
        self.register_buffer("tokenized_prompts_abnormal", tokenized_prompts_abnormal)


    def tokenize(self, texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[
        torch.IntTensor, torch.LongTensor]:
        if isinstance(texts, str):
            texts = [texts]

        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]
        all_tokens = [[sot_token] + self.tokenizer.encode(text) + [eot_token] for text in texts]
        if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token
                else:
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = torch.tensor(tokens)

        return result

    def forward(self, model, selected_tokens = None):
        ctx_normal = self.ctx_normal
        prefix_normal = self.token_prefix_normal
        suffix_normal = self.token_suffix_normal

        prompts_normal = torch.cat(
            [
                # N(the number of template), 1, dim
                prefix_normal,  # (n_cls, 1, dim)
                ctx_normal,  # (n_cls, n_ctx, dim)
                suffix_normal,  # (n_cls, *, dim)
            ],
            dim=2,
        )

        ctx_abnormal = self.ctx_abnormal
        prefix_abnormal = self.token_prefix_abnormal
        suffix_abnormal = self.token_suffix_abnormal

        ctx_normal2 = ctx_normal.expand(-1, self.num_abnormal, -1, -1).reshape(-1, self.num_abnormal, self.n_ctx_normal, self.vis_dim)

        bias = 0
        if selected_tokens != None:
            selected_tokens = selected_tokens.reshape(1, self.vis_dim * self.k)
            bias = self.meta_net(selected_tokens)
            ctx_abnormal = ctx_abnormal + bias

        prompts_abnormal = torch.cat(
            [
                prefix_abnormal,  # (n_cls, 1, dim)
                ctx_normal2,
                ctx_abnormal,  # (n_cls, n_ctx, dim)
                suffix_abnormal,  # (n_cls, *, dim)
            ],
            dim=2,
        )

        _, _, l, d = prompts_normal.shape
        prompts_normal = prompts_normal.reshape(-1, l, d)           # shape: [1,77,768]
        _, _, l, d = prompts_abnormal.shape
        prompts_abnormal = prompts_abnormal.reshape(-1, l, d)       # shape: [10,77,768]

        _, l, d = self.tokenized_prompts_normal.shape
        tokenized_prompts_normal = self.tokenized_prompts_normal.reshape(-1, d)         # shape: [1,77]
        _, l, d = self.tokenized_prompts_abnormal.shape
        tokenized_prompts_abnormal = self.tokenized_prompts_abnormal.reshape(-1, d)     # shape: [10,77]

        text_features_normal = model.encode_text(prompts_normal, tokenized_prompts_normal)      # shape: [1,768]
        text_features_normal = text_features_normal.unsqueeze(1)                                # shape: [1,1,768]

        text_features_abnormal_origin = model.encode_text(prompts_abnormal, tokenized_prompts_abnormal)    # shape: [10,768]
        text_features_abnormal = text_features_abnormal_origin.clone().mean(dim=0, keepdim=True)                   # shape: [1,768]
        text_features_abnormal = text_features_abnormal.unsqueeze(1)                                # shape: [1,1,768]

        text_features = torch.cat([text_features_normal, text_features_abnormal], dim=1)
        text_features = text_features / text_features.norm()
        text_features = text_features.permute(0, 2, 1)

        return text_features,text_features_abnormal_origin,bias


# Prompt 3. Auxiliary semantic embedding.
class AuxiliarySemanticEmbedding(nn.Module):
    def __init__(self, channel, length, depth, is_text, prompting_type, enabled=True):
        super(AuxiliarySemanticEmbedding, self).__init__()

        self.channel = channel
        self.length = length
        self.depth = depth
        self.is_text = is_text
        self.enabled = enabled

        self.prompting_type = prompting_type

        if self.enabled: # only when enabled, the parameters should be constructed
            if 'S' in prompting_type: # static prompts
                # learnable
                self.static_prompts = nn.ParameterList(
                    [nn.Parameter(torch.empty(self.length, self.channel))
                     for _ in range(self.depth)])

                for single_para in self.static_prompts:
                    nn.init.normal_(single_para, std=0.02)

            if 'D' in prompting_type: # dynamic prompts
                self.dynamic_prompts = [0.] # place holder

    def set_dynamic_prompts(self, dynamic_prompts):
        self.dynamic_prompts = dynamic_prompts

    def forward_text(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.enabled:
            length = self.length

            # only prompt the first J layers
            if indx < self.depth:
                if 'S' in self.prompting_type and 'D' in self.prompting_type: # both
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    textual_context = self.dynamic_prompts + static_prompts
                elif 'S' in self.prompting_type:  # static
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    textual_context = static_prompts
                elif 'D' in self.prompting_type:  # dynamic
                    textual_context = self.dynamic_prompts
                else:
                    print('You should at least choose one type of prompts when the prompting branches are not none.')
                    raise NotImplementedError

            if indx == 0:  # for the first layer
                x = x
            else:
                if indx < self.depth:  # replace with learnalbe tokens
                    prefix = x[:1, :, :]
                    suffix = x[1 + length:, :, :]
                    textual_context = textual_context.permute(1, 0, 2).half()
                    x = torch.cat([prefix, textual_context, suffix], dim=0)
                else:  # keep the same
                    x = x
        else:
            x = x

        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x= v_x, attn_mask=attn_mask)

        return x, attn_tmp

    def forward_visual(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.enabled:
            length = self.length

            # only prompt the first J layers
            if indx < self.depth:
                if 'S' in self.prompting_type and 'D' in self.prompting_type: # both
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    visual_context = self.dynamic_prompts + static_prompts
                elif 'S' in self.prompting_type:  # static
                    static_prompts = self.static_prompts[indx].unsqueeze(0).expand(x.shape[1], -1, -1)
                    visual_context = static_prompts
                elif 'D' in self.prompting_type:  # dynamic
                    visual_context = self.dynamic_prompts
                else:
                    print('You should at least choose one type of prompts when the prompting branches are not none.')
                    raise NotImplementedError


            if indx == 0:  # for the first layer
                visual_context = visual_context.permute(1, 0, 2).half()
                x = torch.cat([x, visual_context], dim=0)
            else:
                if indx < self.depth:  # replace with learnalbe tokens
                    prefix = x[0:x.shape[0] - length, :, :]
                    visual_context = visual_context.permute(1, 0, 2).half()
                    x = torch.cat([prefix, visual_context], dim=0)
                else:  # keep the same
                    x = x
        else:
            x = x

        x, attn_tmp = resblock(q_x=x, k_x=k_x, v_x= v_x, attn_mask=attn_mask)

        if self.enabled:
            tokens = x[:x.shape[0] - length, :, :]
        else:
            tokens = x

        return x, tokens, attn_tmp

    def forward(self, resblock, indx, x, k_x=None, v_x=None, attn_mask: Optional[torch.Tensor] = None):
        if self.is_text:
            return self.forward_text(resblock, indx, x, k_x, v_x, attn_mask)
        else:
            return self.forward_visual(resblock, indx, x, k_x, v_x, attn_mask)


def set_auxiliary_semantic_embedding(self, image):
    with torch.no_grad():
        # extract image features
        image_features, _ = self.visual.forward(image, self.output_layers)

    dynamic_visual_prompts = self.dynamic_visual_prompt_generator(image_features)
    dynamic_text_prompts = self.dynamic_text_prompt_generator(image_features)

    self.visual_prompter.set_dynamic_prompts(dynamic_visual_prompts)
    self.text_prompter.set_dynamic_prompts(dynamic_text_prompts)
