# SIMBA tokenizer specification — version 1

## Vocabulary layout

The vocabulary uses fixed IDs so Python and native implementations can agree:

| ID range | Meaning |
|---|---|
| 0 | `<pad>` |
| 1 | `<bos>` |
| 2 | `<eos>` |
| 3 | `<unk>` |
| 4–259 | Individual byte values 0–255 |
| 260 onward | Learned BPE merges, in training order |

The tokenizer operates on UTF-8 bytes, not Unicode code points. Every valid Unicode string can therefore be represented using the 256 byte tokens even if no merge was learned for its characters. The UNK token is reserved for format compatibility and is not emitted by the normal encoder.

## Training algorithm

1. Convert each non-empty training document to UTF-8 bytes.
2. Represent each byte as token ID `4 + byte_value`.
3. Count adjacent token pairs across all documents.
4. Select the most frequent pair. Ties are resolved by the lexicographically smallest pair of token IDs.
5. Replace non-overlapping occurrences of that pair, scanning left to right, with the next token ID.
6. Record the concatenated byte sequence for the new token.
7. Stop at the requested vocabulary size or when the best pair is below minimum frequency.

Training is deterministic for a fixed ordered corpus and configuration. Documents are kept separate, so merges never cross document boundaries.

## Encoding and decoding

Encoding starts from UTF-8 bytes and applies recorded merges in their training order. Decoding expands each token to its byte sequence and decodes the concatenated bytes as UTF-8. Strict decoding is the default; callers may explicitly request replacement or ignore behavior for incomplete/invalid byte streams.

BOS and EOS can be added by the caller. PAD, BOS and EOS are omitted during ordinary decoding. UNK decodes as the Unicode replacement character.

## Saved JSON format

A tokenizer file contains:

- `format`: `simba-byte-bpe`
- `version`: integer format version (currently 1)
- `byte_offset`: fixed value 4
- `special_tokens`: exact ordered special-token list
- `merges`: ordered records containing left ID, right ID and merged token bytes in hexadecimal

Merge IDs are implicit: the first merge is 260, the next is 261, and so on. A loader must validate child references, contiguous IDs, duplicate pairs and that each merged byte sequence equals the concatenation of its children.

## Compatibility requirements

A future C++ implementation must use the same ID layout, UTF-8 byte representation, merge order, left-to-right non-overlapping replacement rule, special-token behavior and file validation. Golden vectors should be added before declaring Python/C++ compatibility complete.

## Current limitations

- This is a straightforward reference implementation, not an optimized production tokenizer.
- The trainer recomputes pair counts each merge; large-corpus training will need a more efficient data structure.
- The JSON format is readable and versioned but is not the final compact binary model container.
- No pretrained model can be assumed compatible with this tokenizer.
