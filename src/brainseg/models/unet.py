"""U-Net implemented from scratch (Ronneberger et al., 2015). To build in Phase 4.

Building blocks: DoubleConv (conv-BN-ReLU x2), Down (max-pool + DoubleConv),
Up (upsample + concatenate the skip connection + DoubleConv), and a 1x1 output conv.
Read `in_channels`, `out_channels` and `base_channels` from `cfg.model`; the
network returns logits (apply sigmoid in the loss or at inference).
"""
