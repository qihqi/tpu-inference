from tpu_inference.layers.common.attention_metadata import AttentionMetadata
import sys
import jax
import jax.numpy as jnp

from tpu_inference.layers.common.attention_metadata import AttentionMetadata 
from typing import Any

def _serialize_aux_data(aux_data: Any) -> bytes:
    return b""

def _deserialize_aux_data(serialized_data: bytes) -> Any:
    return ()

jax.export.register_pytree_node_serialization(
    AttentionMetadata, serialized_name='AttentionMetadata', 
    serialize_auxdata=_serialize_aux_data, deserialize_auxdata=_deserialize_aux_data)

def main():
    fake_state = jnp.zeros((), jnp.float32)
    # these fake values' shape and dtype are based on observations of a deployed vllm engine.
    fake_kv_caches = [jnp.zeros((22022, 128, 8, 2, 128), jnp.bfloat16) for _ in range(4)]
    fake_input_embeds = None
    fake_layer_name_to_kvcache_index = tuple((f"layer_{i}", i) for i in range(4))
    fake_lora_metadata = None
    fake_intermediate_tensors = None

    input_size = 8

    input_ids = jnp.ones((input_size,), jnp.int32)
    fake_input_positions = jnp.zeros(input_ids.shape, jnp.int32)
    fake_attn_metadata = AttentionMetadata(
        input_positions=jnp.zeros((input_size,), jnp.int32),
        block_tables=jnp.zeros((input_size,), jnp.int32),
        seq_lens=jnp.zeros((input_size,), jnp.int32),
        query_start_loc=jnp.zeros((input_size + 1,), jnp.int32),
        request_distribution=jnp.zeros((3,), jnp.int32),
    )

    with open(sys.argv[1], 'rb') as f:
        deserialized = jax.export.deserialize(f.read())

    print('here', deserialized.call(
            fake_state,
            fake_kv_caches,
            input_ids,
            fake_attn_metadata,
            fake_input_embeds,
            fake_input_positions,
            fake_lora_metadata,
            fake_intermediate_tensors,
        ))

if __name__ == "__main__":
    main()