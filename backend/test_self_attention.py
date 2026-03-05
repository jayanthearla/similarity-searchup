"""
Test script for Self-Attention implementation
Verifies that self-attention mechanisms work correctly
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from self_attention import SelfAttention, MultiHeadSelfAttention


def test_self_attention():
    """Test basic self-attention mechanism"""
    print("\n" + "="*70)
    print("TEST 1: Self-Attention Module")
    print("="*70)
    
    # Create module
    attention = SelfAttention(embed_dim=768, num_heads=8, dropout=0.1)
    attention.eval()
    
    # Create dummy input
    batch_size = 4
    seq_length = 197  # 196 patches + 1 CLS token
    embed_dim = 768
    
    x = torch.randn(batch_size, seq_length, embed_dim)
    print(f"\nInput shape: {x.shape}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Sequence length: {seq_length}")
    print(f"  - Embedding dimension: {embed_dim}")
    
    # Forward pass
    with torch.no_grad():
        output = attention(x)
    
    print(f"\nOutput shape: {output.shape}")
    assert output.shape == x.shape, "Output shape mismatch!"
    print("✓ Output shape matches input")
    
    # Check residual connection
    assert torch.allclose(output, x, atol=1e-3) is False, "Output should differ from input"
    print("✓ Self-attention modifies the output (residual applied)")
    
    # Check numerical stability
    assert not torch.isnan(output).any(), "Output contains NaN!"
    assert not torch.isinf(output).any(), "Output contains Inf!"
    print("✓ Output is numerically stable")
    
    print("\n✓ Self-Attention test PASSED\n")
    return True


def test_multi_head_self_attention():
    """Test multi-head self-attention with FFN"""
    print("="*70)
    print("TEST 2: Multi-Head Self-Attention with FFN")
    print("="*70)
    
    # Create module
    transformer_block = MultiHeadSelfAttention(
        embed_dim=768,
        num_heads=8,
        dropout=0.1,
        mlp_ratio=4.0
    )
    transformer_block.eval()
    
    # Create dummy input
    batch_size = 4
    seq_length = 197
    embed_dim = 768
    
    x = torch.randn(batch_size, seq_length, embed_dim)
    print(f"\nInput shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = transformer_block(x)
    
    print(f"Output shape: {output.shape}")
    assert output.shape == x.shape, "Output shape mismatch!"
    print("✓ Output shape matches input")
    
    # Check stability
    assert not torch.isnan(output).any(), "Output contains NaN!"
    assert not torch.isinf(output).any(), "Output contains Inf!"
    print("✓ Output is numerically stable")
    
    print("\n✓ Multi-Head Self-Attention test PASSED\n")
    return True


def test_attention_weights():
    """Test attention weight computation"""
    print("="*70)
    print("TEST 3: Attention Weight Analysis")
    print("="*70)
    
    # Simple 2-head attention for visualization
    attention = SelfAttention(embed_dim=64, num_heads=2, dropout=0.0)
    attention.eval()
    
    # Single token attention
    batch_size = 1
    seq_length = 4
    embed_dim = 64
    
    x = torch.randn(batch_size, seq_length, embed_dim)
    print(f"\nSequence: {seq_length} tokens (CLS + 3 patches)")
    print(f"Embed dim: {embed_dim}")
    print(f"Num heads: 2")
    
    with torch.no_grad():
        output = attention(x)
    
    # Verify output properties
    print(f"\nOutput statistics:")
    print(f"  - Mean: {output.mean().item():.6f}")
    print(f"  - Std: {output.std().item():.6f}")
    print(f"  - Min: {output.min().item():.6f}")
    print(f"  - Max: {output.max().item():.6f}")
    
    print("\n✓ Attention weights test PASSED\n")
    return True


def test_batch_consistency():
    """Test that batching produces consistent results"""
    print("="*70)
    print("TEST 4: Batch Consistency")
    print("="*70)
    
    attention = SelfAttention(embed_dim=768, num_heads=8, dropout=0.0)
    attention.eval()
    
    # Create a single sample
    x_single = torch.randn(1, 197, 768)
    
    # Create a batch with repeated samples
    x_batch = x_single.repeat(4, 1, 1)
    
    with torch.no_grad():
        output_single = attention(x_single)
        output_batch = attention(x_batch)
    
    # Check first sample matches
    matches = torch.allclose(output_single[0], output_batch[0], atol=1e-5)
    print(f"\nSingle sample vs batch first sample:")
    print(f"  - Max difference: {(output_single[0] - output_batch[0]).abs().max().item():.2e}")
    assert matches, "Batch consistency check failed!"
    print("✓ Batch processing produces consistent results")
    
    print("\n✓ Batch consistency test PASSED\n")
    return True


def test_stacked_attention():
    """Test stacking multiple attention layers"""
    print("="*70)
    print("TEST 5: Stacked Attention Layers")
    print("="*70)
    
    # Create multiple attention layers
    num_layers = 3
    layers = nn.ModuleList([
        MultiHeadSelfAttention(embed_dim=768, num_heads=8, mlp_ratio=4.0)
        for _ in range(num_layers)
    ])
    
    for layer in layers:
        layer.eval()
    
    # Input
    x = torch.randn(2, 197, 768)
    print(f"\nInput shape: {x.shape}")
    print(f"Number of stacked layers: {num_layers}")
    
    # Forward through all layers
    with torch.no_grad():
        for i, layer in enumerate(layers):
            x_prev = x.clone()
            x = layer(x)
            diff = (x - x_prev).abs().mean().item()
            print(f"  Layer {i+1} - Output change: {diff:.6f}")
    
    print(f"\nFinal output shape: {x.shape}")
    assert x.shape == (2, 197, 768), "Output shape mismatch!"
    print("✓ Stacked layers produce correct shape")
    
    print("\n✓ Stacked attention test PASSED\n")
    return True


def test_devices():
    """Test on different devices (CPU/GPU if available)"""
    print("="*70)
    print("TEST 6: Device Compatibility")
    print("="*70)
    
    attention = SelfAttention(embed_dim=768, num_heads=8)
    x = torch.randn(2, 197, 768)
    
    devices = ['cpu']
    if torch.cuda.is_available():
        devices.append('cuda')
    
    print(f"\nTesting on: {', '.join(devices)}")
    
    for device_name in devices:
        attention.to(device_name)
        attention.eval()
        x_device = x.to(device_name)
        
        with torch.no_grad():
            output = attention(x_device)
        
        assert output.device.type == device_name, f"Output on wrong device!"
        assert output.shape == x.shape, "Shape mismatch!"
        print(f"  ✓ {device_name.upper()}: OK")
    
    print("\n✓ Device compatibility test PASSED\n")
    return True


def run_all_tests():
    """Run all tests"""
    print("\n" + "="*70)
    print("SELF-ATTENTION IMPLEMENTATION TEST SUITE")
    print("="*70)
    
    tests = [
        test_self_attention,
        test_multi_head_self_attention,
        test_attention_weights,
        test_batch_consistency,
        test_stacked_attention,
        test_devices,
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"\n✗ {test_func.__name__} FAILED")
            print(f"Error: {str(e)}\n")
            failed += 1
    
    # Summary
    print("="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    print("="*70 + "\n")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
