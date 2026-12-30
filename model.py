"""
Build a Mini LLM Inference Server

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - stable_softmax
def stable_softmax(logits):
    # TODO: compute a numerically stable softmax over the last axis of logits.
    trans_logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(trans_logits)
    softmax_logits = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    return softmax_logits
    
    pass

# Step 2 - apply_temperature
def apply_temperature(logits, temperature):
    # TODO: scale logits by 1 / temperature; if temperature <= 0, return logits unchanged (greedy).
    return (logits if temperature <= 0 else (logits / temperature))
    pass

# Step 3 - top_k_filter
import numpy as np

def top_k_filter(logits, k):
    """Mask logits outside the top-k per row to -inf."""
    # TODO: keep only the k largest logits along the last axis, set the rest to -inf
    if k >= logits.shape[-1]:
        return logits
    
    threshold = np.partition(logits, -k, axis=-1)[..., -k, None]
    top_k_logits = np.where(logits >= threshold, logits, -np.inf)
    return top_k_logits
    pass

# Step 4 - top_p_filter
def top_p_filter(logits, p):
    # TODO: keep smallest set of tokens whose cumulative prob >= p, mask the rest to -inf.
    probs = stable_softmax(logits)
    sort_idx = np.argsort(-probs, axis=-1)
    sorted_probs = np.take_along_axis(probs, sort_idx, axis=-1)
    cumsum_probs = np.cumsum(sorted_probs, axis=-1)
    
    # create mask
    mask = np.zeros_like(logits, dtype=bool)
    # keep the first token
    # there is no token after the next token
    mask[..., 1:] = cumsum_probs[..., :-1] >= p
    original_mask = np.zeros_like(logits)
    np.put_along_axis(original_mask, sort_idx, mask, axis=-1)
    
    return np.where(original_mask, -np.inf, logits)
    pass

# Step 5 - sample_from_probs
def sample_from_probs(probs, rng):
    # TODO: draw a single token id from the categorical distribution probs using rng
    return int(rng.choice(len(probs), p=probs)) 
    pass

# Step 6 - greedy_select
def greedy_select(logits):
    # TODO: return the index of the maximum logit (ties -> lowest index).
    max_idx = np.argmax(logits)
    return max_idx
    pass

# Step 7 - build_vocab
def build_vocab(corpus, special_tokens):
    # TODO: build a character-level vocab; specials get the lowest ids, then sorted unique chars.
    result = set()
    for c in corpus:
        result.update(c)
    
    tokens = list(special_tokens) + sorted(result)

    # use enumerate to build the dict
    vocab = {tok: i for i, tok in enumerate(tokens)}

    return {
        'token_to_id': vocab,
        'id_to_token': tokens
    }
    pass

# Step 8 - encode_prompt
def encode_prompt(text, vocab, add_bos=True):
    # TODO: encode text into token ids using vocab, optionally prepending <bos>.
    ids = []
    if add_bos:
        ids.append(vocab['token_to_id']['<bos>'])
    
    for c in text:
        if c in vocab['token_to_id']:
            ids.append(vocab['token_to_id'][c])
        else:
            ids.append(vocab['token_to_id']['<unk>'])

    return ids
    pass

# Step 9 - decode_tokens
def decode_tokens(token_ids, vocab, skip_special=True):
    # TODO: convert token ids back into a string using vocab['id_to_token'], optionally skipping specials.
    result = []
    special = ['<bos>', '<eos>', '<pad>', '<unk>']

    for idx in token_ids:
        if skip_special:
            if vocab['id_to_token'][idx] not in special: 
                result.append(vocab['id_to_token'][idx])
        else:
            result.append(vocab['id_to_token'][idx])

    return ''.join(result)
    pass

# Step 10 - embed_tokens
import numpy as np

def embed_tokens(token_ids, embedding_matrix):
    # TODO: return the (T, D) embedding rows for each token id in token_ids
    return embedding_matrix[token_ids]
    pass

# Step 11 - linear_projection
def linear_projection(x, weight, bias=None):
    # TODO: Apply y = x @ weight + bias, with bias optional and broadcasting over leading axes.
    # x (..., D_in), weight (D_in, D_out), bias (D_out, )
    if bias is None:
        return x @ weight
    
    else:
        return x @ weight + bias
 
    pass

# Step 12 - init_kv_cache
import numpy as np

def init_kv_cache(max_seq_len, d_model):
    # TODO: allocate empty K and V buffers and a length counter for a single sequence
    return {
        'K': np.zeros((max_seq_len, d_model), dtype=np.float32),
        'V': np.zeros((max_seq_len, d_model), dtype=np.float32),
        'length': 0
    }
    pass

# Step 13 - append_kv
import numpy as np

def append_kv(cache, k_new, v_new):
    # TODO: write k_new and v_new into the cache starting at cache['length'] and bump length.
    # shape k_new, v_new: (t, d_model)
    length = cache['length']
    t = k_new.shape[0]

    # advance by t
    cache['K'][length:length+t] = k_new
    cache['V'][length:length+t] = v_new
    cache['length'] = length + t

    return cache
    pass

# Step 14 - causal_attention
import numpy as np

def causal_attention(q, k, v, is_causal=True):
    # TODO: scaled dot-product attention with optional causal mask, returns (Tq, D)
    # q: (Tq, D), k: (Tk, D)
    # attn: (Tq, D)
    Tq, D = q.shape
    Tk = k.shape[0]
    qk = (q @ k.T) / np.sqrt(D)
    
    if is_causal is True:
        # mask: (Tq, Tk)
        mask = np.ones((Tq, Tk)) * -np.inf
        offset = 1 + (Tk - Tq)
        mask = np.triu(mask, k=offset)
        qk = qk + mask
        
    return stable_softmax(qk) @ v

    pass

# Step 15 - model_prefill
def model_prefill(token_ids, params):
    # TODO: embed tokens, project Q/K/V, fill the KV cache, run causal attention, return last-position logits.
    token_embedding = embed_tokens(token_ids, params['embedding'])
    q = linear_projection(token_embedding, params['Wq'], bias=None)
    k = linear_projection(token_embedding, params['Wk'], bias=None)
    v = linear_projection(token_embedding, params['Wv'], bias=None)

    max_seq_len = params['max_seq_len']
    D = q.shape[-1]
    cache = init_kv_cache(max_seq_len, D)
    cache_append = append_kv(cache, k, v)

    causal_attn = causal_attention(q, k, v, is_causal=True)
    project_attn = linear_projection(causal_attn, params['Wo'], bias=None)
    final_logits = linear_projection(project_attn[-1], params['W_out'], bias=None)

    return final_logits, cache
    pass

# Step 16 - model_decode_step
def model_decode_step(token_id, cache, params):
    """Advance generation by one token using the existing KV cache."""
    # TODO: advance generation by one token using the existing KV cache and return next-token logits
    token_embedding = embed_tokens([token_id], params['embedding'])
    q_new = linear_projection(token_embedding, params['Wq'], bias=None)
    k_new = linear_projection(token_embedding, params['Wk'], bias=None)
    v_new = linear_projection(token_embedding, params['Wv'], bias=None)

    # new cache is the newly calculated k, v, need to append to the history k, v
    new_cache = append_kv(cache, k_new, v_new)
    length = cache['length']
    k_all = cache['K'][0:length]
    v_all = cache['V'][0:length]

    new_attn = causal_attention(q_new, k_all, v_all, is_causal=True)
    project_attn = linear_projection(new_attn, params['Wo'], bias=None)
    new_logits = linear_projection(project_attn[-1], params['W_out'], bias=None)

    return new_logits, new_cache
    pass

# Step 17 - blocks_needed
def blocks_needed(num_tokens, block_size):
    # TODO: return the number of fixed-size blocks needed to store num_tokens tokens.
    block = int((num_tokens + block_size - 1) // block_size)
    return 0 if num_tokens == 0 else block 
    pass

# Step 18 - init_block_allocator
def init_block_allocator(num_blocks, block_size, d_model):
    # TODO: build the paged KV allocator dict with K_blocks, V_blocks, free_list, seq_tables, and config.
    return {
        'K_blocks': np.zeros((num_blocks, block_size, d_model), dtype=np.float32),
        'V_blocks': np.zeros((num_blocks, block_size, d_model), dtype=np.float32),
        'free_list': list(range(num_blocks)),
        'block_size': block_size,
        'num_blocks': num_blocks,
        'd_model': d_model,
        'seq_tables': {}
    }
    pass

# Step 19 - allocate_block
def allocate_block(allocator, seq_id):
    # TODO: pop one free block id and append it to allocator['seq_tables'][seq_id]; raise RuntimeError if OOM.
    if len(allocator['free_list']) == 0:
        raise RuntimeError("OOM")
    
    else:
        block_id = allocator['free_list'].pop()
        if seq_id not in allocator['seq_tables']:
            allocator['seq_tables'][seq_id] = []
        allocator['seq_tables'][seq_id].append(block_id)

    return block_id
    pass

# Step 20 - free_block
def free_block(allocator, block_id):
    # TODO: return block_id to allocator['free_list']
    return allocator['free_list'].append(block_id)
    pass

# Step 21 - append_to_paged_cache
def append_to_paged_cache(allocator, seq_id, k_new, v_new):
    """Write t new K/V rows into the sequence's paged blocks, allocating as needed."""
    # TODO: append k_new/v_new (t, d_model) rows into seq_id's paged blocks, growing the block table when needed.
    if 'seq_lengths' not in allocator:
        allocator['seq_lengths'] = {}
    if seq_id in allocator['seq_lengths']:
        L = allocator['seq_lengths'].get(seq_id, 0)
    else:
        allocator['seq_lengths'][seq_id] = 0
        L = 0
    
    # compute new length and blocks needed
    t, d_model = k_new.shape
    block_size = allocator['block_size']
    L_new = L + t
    need_blocks = blocks_needed(L_new, block_size)

    # if there is enough blocks to store k_new and v_new
    # recursion method
    '''
    if len(allocator['seq_tables'].get(seq_id, [])) < need_blocks:
        allocate_block(allocator, seq_id)
        return append_to_paged_cache(allocator, seq_id, k_new, v_new) 
    '''
    while len(allocator['seq_tables'].get(seq_id, [])) < need_blocks:
        allocate_block(allocator, seq_id)

    K_blocks = allocator['K_blocks']
    V_blocks = allocator['V_blocks']

    for i in range(t):
        # the position of the new token
        pos = L + i
        # logic block
        b = pos // block_size
        # the position index in the block
        pi = pos % block_size
        # find the physical block id based on the logical block id
        phy_block = allocator['seq_tables'][seq_id][b] 
        # append the k_new and v_new 
        K_blocks[phy_block, pi] = k_new[i]
        V_blocks[phy_block, pi] = v_new[i]
        
    # after the loop, pos = L + t
    allocator['seq_lengths'][seq_id] = L + t

    return allocator
    pass

# Step 22 - gather_kv_from_blocks
def gather_kv_from_blocks(allocator, seq_id):
    # TODO: reconstruct contiguous (length, d_model) K and V from the sequence's paged blocks.
    # read physical block IDs
    table = allocator['seq_tables'][seq_id]
    # read sequence length (how many tokens in the seq_id)
    length = allocator['seq_lengths'][seq_id]
    # block size
    B = allocator['block_size']
    d_model = allocator['d_model']

    # preallocate k and v
    K = np.zeros((length, d_model), dtype=np.float32)
    V = np.zeros((length, d_model), dtype=np.float32)
    K_blocks = allocator['K_blocks']
    V_blocks = allocator['V_blocks']

    # loop over the physical blocks to find k, v
    for i, bid in enumerate(table):
        # slice size
        n = min((i+1)*B, length) - i*B
        K[i*B:min((i+1)*B, length)] = K_blocks[bid, :n]
        V[i*B:min((i+1)*B, length)] = V_blocks[bid, :n]

    return K, V
    
    pass

# Step 23 - paged_attention_step
def paged_attention_step(q, allocator, seq_id):
    # TODO: gather K, V for seq_id from the paged allocator and run causal attention with q
    # gather K, V
    k_new, v_new = gather_kv_from_blocks(allocator, seq_id)
    attn = causal_attention(q, k_new, v_new)
    return attn
    pass

# Step 24 - free_sequence_blocks
def free_sequence_blocks(allocator, seq_id):
    # TODO: release all blocks owned by seq_id and remove its entry from seq_tables.
    # get the physical ids
    if seq_id not in allocator['seq_tables']:
        return None
    
    block_ids = allocator['seq_tables'][seq_id]

    for bid in block_ids.copy():
        free_block(allocator, bid)
    
    # remove the sequence from the block table
    allocator['seq_tables'].pop(seq_id, None)
    return None

    pass

# Step 25 - kv_blocks_in_use
def kv_blocks_in_use(allocator):
    # TODO: report allocator usage as {'used': int, 'free': int, 'total': int}.
    total = allocator['num_blocks']
    free = len(allocator['free_list'])
    used = total - free

    return {
        'used': used,
        'free': free,
        'total': total
    }
    pass

# Step 26 - make_request
def make_request(request_id, prompt_token_ids, max_new_tokens, sampling_params):
    # TODO: package the request id, prompt tokens, generation budget, and sampling params into a dict.
    return {
        'request_id': request_id,
        'prompt_token_ids': prompt_token_ids.copy(),
        'max_new_tokens': max_new_tokens,
        'sampling_params': sampling_params
    }
    pass

# Step 27 - init_sequence_state
def init_sequence_state(request, params):
    # TODO: Initialize per-sequence state by running prefill and storing cache/logits.
    token_ids = request['prompt_token_ids']
    logits, cache = model_prefill(token_ids, params)
    return {
        'request_id': request['request_id'],
        'request': request,
        'prompt_token_ids': request['prompt_token_ids'],
        'generated': [],
        'cache': cache,
        'last_logits': logits,
        'done': False,
        'sampling_params': request['sampling_params'],
        'max_new_tokens': request['max_new_tokens']
    }
    pass

# Step 28 - sequence_decode_step
def sequence_decode_step(state, params, rng):
    # TODO: sample next token from state['last_logits'], advance cache via model_decode_step, append token.
    # poll out the parameters
    sp = state['sp']
    greedy = sp['greedy']
    temperature = sp['temperature']
    top_k = sp['top_k']
    top_p = sp['top_p']

    softmax = stable_softmax(state['last_logits'])

    pass

