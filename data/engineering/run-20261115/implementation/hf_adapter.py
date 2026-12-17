"""Use the supported Transformers LogitsProcessor API for external randomness.

The processor performs sampling and emits a single finite score. The standard
(non-sampling) generate loop then emits that token and manages its normal cache.
Single-request batches only; this is an offline reference, not a serving engine.
"""
from __future__ import annotations

import time
import numpy as np
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                          LogitsProcessor, TemperatureLogitsWarper, TopPLogitsWarper)
from transformers.generation.streamers import BaseStreamer

from entropy_source import sample_indices


def filtered_distribution(input_ids, scores, temperature=1.0, top_p=0.9):
    if scores.ndim != 2 or scores.shape[0] != 1:
        raise ValueError('external entropy adapter supports batch size 1')
    scores = TemperatureLogitsWarper(float(temperature))(input_ids, scores)
    scores = TopPLogitsWarper(float(top_p))(input_ids, scores)
    support = torch.where(torch.isfinite(scores[0]))[0]
    if support.numel() == 0 or torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError('invalid filtered logits')
    # The upstream filter keeps its original dtype. Normalize the retained
    # scores in float64 and use vocabulary-ID order for the reference CDF.
    probs = torch.softmax(scores[0, support].to(device='cpu', dtype=torch.float64), -1).numpy()
    return support.cpu().numpy(), probs


class ExternalSamplingProcessor(LogitsProcessor):
    def __init__(self, source, temperature=1.0, top_p=0.9):
        self.source = source
        self.temperature = temperature
        self.top_p = top_p
        self.seconds = 0.0
        self.trace = []

    def __call__(self, input_ids, scores):
        start = time.perf_counter()
        support, probs = filtered_distribution(input_ids, scores, self.temperature, self.top_p)
        u = self.source.uniform()[0]
        index = int(sample_indices(probs, u))
        token = int(support[index])
        chosen = torch.full_like(scores, -float('inf'))
        chosen[0, token] = 0
        self.trace.append(dict(token=token, probability=float(probs[index]),
                               top_token=bool(index == np.argmax(probs)), candidates=len(support)))
        self.seconds += time.perf_counter() - start
        return chosen


class TokenClock(BaseStreamer):
    def __init__(self):
        self.prompt_seen = False
        self.first_time = None
        self.count = 0

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        if self.first_time is None:
            self.first_time = time.perf_counter()
        self.count += value.numel()

    def end(self):
        pass


class TransformersRunner:
    def __init__(self, model_path, threads=4):
        torch.set_num_threads(threads)
        # Configure once, before interop work begins; callers create one runner.
        torch.set_num_interop_threads(1)
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa')
        self.model.to('cpu').eval()
        self.load_seconds = time.perf_counter() - start
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.tokenizer.eos_token_id

    def encode(self, prompt):
        return self.tokenizer(prompt, return_tensors='pt')

    @torch.inference_mode()
    def first_distribution(self, inputs, temperature=1.0, top_p=0.9):
        scores = self.model(**inputs).logits[:, -1, :]
        return filtered_distribution(inputs['input_ids'], scores, temperature, top_p)

    @torch.inference_mode()
    def generate(self, inputs, source=None, steps=24, seed=0, temperature=1.0, top_p=0.9):
        processor = ExternalSamplingProcessor(source, temperature, top_p) if source is not None else None
        if processor is None:
            torch.manual_seed(seed)
        config = GenerationConfig(
            do_sample=processor is None, max_new_tokens=steps, use_cache=True,
            eos_token_id=None, pad_token_id=self.pad, top_k=0 if processor is None else 50,
            temperature=temperature if processor is None else 1.0,
            top_p=top_p if processor is None else 1.0)
        clock = TokenClock()
        before = source.state() if source is not None else None
        start = time.perf_counter()
        output = self.model.generate(**inputs, generation_config=config,
                                     logits_processor=[processor] if processor is not None else None,
                                     streamer=clock)
        end = time.perf_counter()
        tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
        if len(tokens) != steps or clock.count != steps:
            raise RuntimeError('fixed-length benchmark did not emit the requested token count')
        return dict(tokens=tokens, text=self.tokenizer.decode(tokens, skip_special_tokens=True),
                    seconds=end - start, ttft_seconds=clock.first_time - start,
                    tokens_per_second=len(tokens) / (end - start), input_tokens=int(inputs['input_ids'].shape[1]),
                    sampler_seconds=processor.seconds if processor else None,
                    trace=processor.trace if processor else None, source_before=before,
                    source_after=source.state() if source is not None else None)
