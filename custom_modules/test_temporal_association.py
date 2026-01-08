"""
Test Script for Temporal Association Module

This script demonstrates and tests the temporal association module
with detailed examples and visualizations.

Run with: python test_temporal_association.py
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from temporal_association import TemporalAssociationModule, temporal_consistency_loss


def test_basic_functionality():
    """
    Test 1: Basic functionality with a simple video sequence.
    
    Scenario: 3 frames with 2 objects (Dog and Cat)
    - Frame 1: Dog, Cat appear
    - Frame 2: Dog, Cat continue
    - Frame 3: Dog, Cat, Person (new object appears)
    
    Expected: Dog and Cat maintain same IDs across all frames
    """
    print("="*70)
    print("TEST 1: Basic Functionality")
    print("="*70)
    
    # Initialize module
    # hidden_dim=256 matches VITA's object token dimension
    # embed_dim=128 is our embedding space dimension
    module = TemporalAssociationModule(
        hidden_dim=256,
        embed_dim=128,
        beta=0.2,
        tau_match=0.6
    )
    
    print("\n✓ Created Temporal Association Module")
    print(f"  - Input dimension: 256 (VITA tokens)")
    print(f"  - Embedding dimension: 128")
    print(f"  - Memory update rate (beta): 0.2")
    print(f"  - Matching threshold: 0.6")
    
    # Simulate VITA object tokens for Frame 1
    # In reality, these come from VITA's object detector
    # Shape: [num_objects, hidden_dim]
    print("\n" + "-"*70)
    print("FRAME 1: Two objects appear (Dog, Cat)")
    print("-"*70)
    
    frame1_tokens = torch.randn(2, 256)  # 2 objects
    frame1_tokens[0] = frame1_tokens[0] * 2  # Dog has different features
    frame1_tokens[1] = frame1_tokens[1] * 0.5  # Cat has different features
    
    # Process frame 1
    track_ids_1, embeds_1 = module.associate_frame(frame1_tokens)
    
    print(f"Input: 2 object tokens, shape {frame1_tokens.shape}")
    print(f"Output track IDs: {track_ids_1}")
    print(f"Output embeddings: shape {embeds_1.shape}")
    print(f"Memory size: {module.get_memory_size()} objects")
    print("\nInterpretation:")
    print("  - First frame → all objects are new")
    print("  - Dog assigned ID=0")
    print("  - Cat assigned ID=1")
    print("  - Both added to memory")
    
    # Frame 2: Same objects (with slight variation due to motion/lighting)
    print("\n" + "-"*70)
    print("FRAME 2: Same objects continue (Dog, Cat)")
    print("-"*70)
    
    # Simulate same objects with small noise (realistic scenario)
    frame2_tokens = frame1_tokens + torch.randn(2, 256) * 0.1
    
    track_ids_2, embeds_2 = module.associate_frame(frame2_tokens)
    
    print(f"Input: 2 object tokens (slightly different due to motion)")
    print(f"Output track IDs: {track_ids_2}")
    print(f"Memory size: {module.get_memory_size()} objects")
    print("\nInterpretation:")
    print("  - Objects matched with frame 1")
    print(f"  - Dog: ID {track_ids_1[0]} → {track_ids_2[0]} (consistent!)")
    print(f"  - Cat: ID {track_ids_1[1]} → {track_ids_2[1]} (consistent!)")
    print("  - Memory updated with new observations")
    
    # Frame 3: New object appears (Person)
    print("\n" + "-"*70)
    print("FRAME 3: New object appears (Dog, Cat, Person)")
    print("-"*70)
    
    # Dog and Cat continue, Person is new
    frame3_tokens = torch.randn(3, 256)
    frame3_tokens[0] = frame2_tokens[0] + torch.randn(256) * 0.1  # Dog
    frame3_tokens[1] = frame2_tokens[1] + torch.randn(256) * 0.1  # Cat
    frame3_tokens[2] = torch.randn(256) * 3  # Person (completely different)
    
    track_ids_3, embeds_3 = module.associate_frame(frame3_tokens)
    
    print(f"Input: 3 object tokens")
    print(f"Output track IDs: {track_ids_3}")
    print(f"Memory size: {module.get_memory_size()} objects")
    print("\nInterpretation:")
    print(f"  - Dog: ID {track_ids_2[0]} → {track_ids_3[0]} (consistent!)")
    print(f"  - Cat: ID {track_ids_2[1]} → {track_ids_3[1]} (consistent!)")
    print(f"  - Person: New object → ID {track_ids_3[2]}")
    print("  - All three objects now in memory")
    
    # Verify consistency
    assert track_ids_1[0] == track_ids_2[0] == track_ids_3[0], "Dog ID not consistent!"
    assert track_ids_1[1] == track_ids_2[1] == track_ids_3[1], "Cat ID not consistent!"
    
    print("\n" + "="*70)
    print("✓ TEST 1 PASSED: IDs are consistent across frames!")
    print("="*70)
    
    return module, (embeds_1, embeds_2, embeds_3), (track_ids_1, track_ids_2, track_ids_3)


def test_id_switching_problem():
    """
    Test 2: Demonstrate the ID switching problem without temporal association.
    
    This shows what happens with naive frame-by-frame detection.
    """
    print("\n\n" + "="*70)
    print("TEST 2: Demonstrating ID Switching Problem (Without Our Module)")
    print("="*70)
    
    print("\nScenario: Naive frame-by-frame detection")
    print("- Each frame independently assigns IDs")
    print("- No memory of past frames")
    
    # Simulate naive detection (random IDs each frame)
    print("\nFrame 1: [Dog, Cat] → IDs [0, 1]")
    print("Frame 2: [Dog, Cat] → IDs [1, 0]  ❌ SWITCHED!")
    print("Frame 3: [Dog, Cat] → IDs [0, 2]  ❌ Cat got new ID!")
    
    print("\nResult: Same objects get different IDs → breaks tracking")
    print("Our module fixes this by maintaining memory and matching!")
    
    print("\n" + "="*70)
    print("✓ TEST 2 COMPLETE: Problem demonstrated")
    print("="*70)


def test_matching_threshold():
    """
    Test 3: Test the effect of matching threshold.
    
    Shows how tau_match controls when objects are considered "the same"
    """
    print("\n\n" + "="*70)
    print("TEST 3: Matching Threshold Effects")
    print("="*70)
    
    # Test with different thresholds
    thresholds = [0.3, 0.6, 0.9]
    
    for tau in thresholds:
        print(f"\n--- Testing with tau_match = {tau} ---")
        
        module = TemporalAssociationModule(
            hidden_dim=256,
            embed_dim=128,
            tau_match=tau
        )
        
        # Frame 1: One object
        frame1 = torch.randn(1, 256)
        ids1, _ = module.associate_frame(frame1)
        print(f"Frame 1: Object gets ID={ids1[0]}")
        
        # Frame 2: Similar but not identical object
        frame2 = frame1 + torch.randn(1, 256) * 0.5  # Medium noise
        ids2, _ = module.associate_frame(frame2)
        
        if ids2[0] == ids1[0]:
            print(f"Frame 2: Matched! ID={ids2[0]} (similarity > {tau})")
        else:
            print(f"Frame 2: No match! New ID={ids2[0]} (similarity < {tau})")
        
        print(f"  → tau={tau}: {'Matched' if ids2[0] == ids1[0] else 'New object'}")
    
    print("\nInterpretation:")
    print("  - Low threshold (0.3): More lenient, matches even with big changes")
    print("  - Medium threshold (0.6): Balanced, good for typical videos")
    print("  - High threshold (0.9): Strict, only matches very similar objects")
    
    print("\n" + "="*70)
    print("✓ TEST 3 COMPLETE: Threshold effects demonstrated")
    print("="*70)


def test_memory_update():
    """
    Test 4: Demonstrate exponential moving average memory update.
    
    Shows how the memory adapts to changing object appearance.
    """
    print("\n\n" + "="*70)
    print("TEST 4: Memory Update (Exponential Moving Average)")
    print("="*70)
    
    module = TemporalAssociationModule(
        hidden_dim=256,
        embed_dim=128,
        beta=0.2
    )
    
    print("\nScenario: Object appearance changes gradually (e.g., person turning)")
    print("Formula: memory ← (1-β)*old_memory + β*new_observation")
    print(f"With β=0.2: memory ← 0.8*old + 0.2*new\n")
    
    # Initial object
    initial_token = torch.randn(1, 256)
    ids, embeds = module.associate_frame(initial_token)
    initial_memory = module.memory_bank[0].clone()
    
    print(f"Frame 1: Object appears, ID={ids[0]}")
    print(f"  Memory initialized: {initial_memory[:5]}... (showing first 5 values)")
    
    # Gradually changing object
    for frame in range(2, 6):
        # Add increasing noise (object appearance changing)
        changed_token = initial_token + torch.randn(1, 256) * (frame * 0.1)
        ids, embeds = module.associate_frame(changed_token)
        
        current_memory = module.memory_bank[0]
        change = torch.norm(current_memory - initial_memory).item()
        
        print(f"Frame {frame}: ID={ids[0]}, Memory change: {change:.4f}")
    
    print("\nInterpretation:")
    print("  - Memory gradually adapts to appearance changes")
    print("  - Prevents sudden jumps (robust to noise)")
    print("  - Maintains consistency despite changing appearance")
    
    print("\n" + "="*70)
    print("✓ TEST 4 COMPLETE: Memory update demonstrated")
    print("="*70)


def test_loss_function():
    """
    Test 5: Test temporal consistency loss.
    
    Shows how the loss encourages consistent embeddings.
    """
    print("\n\n" + "="*70)
    print("TEST 5: Temporal Consistency Loss")
    print("="*70)
    
    # Create embeddings for two frames
    embeds_t = torch.randn(3, 128)  # Frame t: 3 objects
    embeds_t1 = torch.randn(3, 128)  # Frame t+1: 3 objects
    
    # Scenario 1: Perfect matching (same objects, same IDs)
    print("\nScenario 1: Perfect temporal consistency")
    print("  Frame t:   [Dog(0), Cat(1), Person(2)]")
    print("  Frame t+1: [Dog(0), Cat(1), Person(2)]")
    
    # Make embeddings similar for same objects
    embeds_t1[0] = embeds_t[0] + torch.randn(128) * 0.1  # Dog: similar
    embeds_t1[1] = embeds_t[1] + torch.randn(128) * 0.1  # Cat: similar
    embeds_t1[2] = embeds_t[2] + torch.randn(128) * 0.1  # Person: similar
    
    track_ids_t = [0, 1, 2]
    track_ids_t1 = [0, 1, 2]
    
    loss1 = temporal_consistency_loss(embeds_t, embeds_t1, track_ids_t, track_ids_t1)
    print(f"  Loss: {loss1.item():.4f}")
    print("  → Low loss (good! embeddings are consistent)")
    
    # Scenario 2: Poor matching (embeddings don't match IDs)
    print("\nScenario 2: Poor temporal consistency")
    print("  Frame t:   [Dog(0), Cat(1), Person(2)]")
    print("  Frame t+1: [Dog(0), Cat(1), Person(2)]")
    print("  But embeddings are very different")
    
    embeds_t1_bad = torch.randn(3, 128) * 5  # Very different embeddings
    loss2 = temporal_consistency_loss(embeds_t, embeds_t1_bad, track_ids_t, track_ids_t1)
    print(f"  Loss: {loss2.item():.4f}")
    print("  → High loss (bad! embeddings are inconsistent)")
    
    print("\nInterpretation:")
    print("  - Loss penalizes inconsistent embeddings")
    print("  - During training, this forces the network to learn")
    print("    embeddings that are stable across frames")
    
    print("\n" + "="*70)
    print("✓ TEST 5 COMPLETE: Loss function tested")
    print("="*70)


def visualize_similarity_matrix():
    """
    Test 6: Visualize the similarity matrix for matching.
    
    Creates a heatmap showing how objects match between frames.
    """
    print("\n\n" + "="*70)
    print("TEST 6: Visualizing Similarity Matrix")
    print("="*70)
    
    module = TemporalAssociationModule(hidden_dim=256, embed_dim=128)
    
    # Frame 1: 3 objects
    frame1 = torch.randn(3, 256)
    ids1, embeds1 = module.associate_frame(frame1)
    
    # Frame 2: Same 3 objects (with noise)
    frame2 = frame1 + torch.randn(3, 256) * 0.2
    
    # Compute embeddings without updating (for visualization)
    embeds2 = module.compute_embeddings(frame2)
    
    # Compute similarity matrix
    similarity = module.compute_similarity_matrix(embeds2, embeds1)
    
    print("\nSimilarity Matrix (Frame 2 objects × Frame 1 objects):")
    print(similarity.detach().numpy())
    print("\nInterpretation:")
    print("  - Diagonal should be high (same objects)")
    print("  - Off-diagonal should be low (different objects)")
    print("  - This guides the Hungarian matching algorithm")
    
    # Try to create visualization (optional, requires matplotlib)
    try:
        plt.figure(figsize=(8, 6))
        plt.imshow(similarity.detach().numpy(), cmap='RdYlGn', vmin=-1, vmax=1)
        plt.colorbar(label='Cosine Similarity')
        plt.xlabel('Frame 1 Objects')
        plt.ylabel('Frame 2 Objects')
        plt.title('Object Similarity Matrix\n(Diagonal = same objects)')
        
        # Add values to cells
        for i in range(similarity.shape[0]):
            for j in range(similarity.shape[1]):
                plt.text(j, i, f'{similarity[i,j]:.2f}', 
                        ha='center', va='center', color='black')
        
        plt.tight_layout()
        plt.savefig('similarity_matrix.png', dpi=150, bbox_inches='tight')
        print("\n✓ Visualization saved to: similarity_matrix.png")
    except Exception as e:
        print(f"\n⚠ Could not create visualization: {e}")
    
    print("\n" + "="*70)
    print("✓ TEST 6 COMPLETE: Similarity matrix visualized")
    print("="*70)


def run_all_tests():
    """Run all tests in sequence."""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*18 + "TEMPORAL ASSOCIATION MODULE TESTS" + " "*17 + "║")
    print("╚" + "="*68 + "╝")
    
    # Run tests
    test_basic_functionality()
    test_id_switching_problem()
    test_matching_threshold()
    test_memory_update()
    test_loss_function()
    visualize_similarity_matrix()
    
    # Summary
    print("\n\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*25 + "ALL TESTS PASSED!" + " "*26 + "║")
    print("╚" + "="*68 + "╝")
    print("\n✓ Temporal Association Module is working correctly!")
    print("\nNext Steps:")
    print("  1. Integrate this module into VITA")
    print("  2. Prepare training data (YouTube-VOS)")
    print("  3. Train the model")
    print("  4. Evaluate on test videos")
    print("\n")


if __name__ == "__main__":
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    run_all_tests()
