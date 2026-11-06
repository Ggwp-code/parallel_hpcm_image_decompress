"""Dependency-preserving decoder variants; the reference checkout is immutable."""

from contextlib import contextmanager, nullcontext

VARIANTS = ('upstream', 'deferred-serial', 'fusion-overlap')
_ABSENT = object()


@contextmanager
def decoder_variant(model, name, annotate=False):
    import torch
    if name not in VARIANTS:
        raise ValueError(f'Unknown decoder variant: {name}')
    if '_hpcm_execution_variant' in model.__dict__:
        raise RuntimeError('Decoder variant contexts cannot be nested on one model')
    if model.training:
        raise RuntimeError('Execution variants require an evaluation model')
    model._hpcm_execution_variant = name
    pending = []
    overrides = []

    def region(label):
        return torch.profiler.record_function(label) if annotate else nullcontext()

    def override(owner, attribute, function):
        overrides.append((owner, attribute, owner.__dict__.get(attribute, _ABSENT)))
        setattr(owner, attribute, function)

    def request_fusion(context, previous, original):
        if pending:
            raise RuntimeError('A context update was requested before the previous step decoded')
        output = torch.empty_like(previous)
        pending.append((original, context, previous, output))
        return output

    def decode_symbols(indexes, cdfs, lengths, offsets, decoder):
        # Finish host preparation before submitting fusion, otherwise the .cpu()
        # synchronization would serialize fusion and native entropy decoding.
        with region('hpcm.index_to_host'):
            host_indexes = indexes.reshape(-1).int().cpu().numpy()
        if pending:
            original, context, previous, output = pending.pop()
            with region('hpcm.fusion_compute'):
                output.copy_(original(context, previous))
            if name == 'deferred-serial':
                torch.cuda.current_stream().synchronize()
        with region('hpcm.rans_native'):
            values = decoder.decode_stream(host_indexes, cdfs, lengths, offsets)
        with region('hpcm.symbols_to_device'):
            return torch.tensor(values, device=indexes.device, dtype=torch.float32).reshape(indexes.size())

    try:
        if name != 'upstream':
            for module in [model.attn_s1, model.attn_s2, model.attn_s3]:
                original = module.forward
                def deferred(context, previous, original=original):
                    return request_fusion(context, previous, original)
                override(module, 'forward', deferred)
            override(model, 'decompress_symbols', decode_symbols)
        yield model
        if pending:
            raise RuntimeError('Decoder exited with an unfinished context update')
    finally:
        for owner, attribute, previous in reversed(overrides):
            if previous is _ABSENT:
                owner.__dict__.pop(attribute, None)
            else:
                setattr(owner, attribute, previous)
        model.__dict__.pop('_hpcm_execution_variant', None)
