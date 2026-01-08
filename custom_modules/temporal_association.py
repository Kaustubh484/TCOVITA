"""
Temporal Association Module for VITA

This module implements TCOVIS-inspired temporal consistency for video instance segmentation.
It maintains consistent object IDs across video frames by:
1. Computing comparable embeddings for object tokens
2. Maintaining a memory bank of past object representations
3. Using Hungarian algorithm for optimal matching
4. Updating memory with exponential moving average

Author: Your Name
Date: November 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Optional


class TemporalAssociationModule(nn.Module):
    """
    Temporal Association Module for maintaining consistent object IDs across frames.
    
    This module takes object tokens from VITA and ensures that the same object
    gets the same ID across all frames in a video sequence.
    
    Architecture:
        Object Token (from VITA) 
            ↓
        Embedding Head (2-layer MLP)
            ↓
        L2-Normalized Embedding
            ↓
        Hungarian Matching with Memory Bank
            ↓
        Consistent Object ID
    
    Args:
        hidden_dim (int): Dimension of input object tokens from VITA (default: 256)
        embed_dim (int): Dimension of output embeddings (default: 128)
        beta (float): Memory update rate for exponential moving average (default: 0.2)
                     Higher = more weight on new observations
                     Lower = more stable memory
        tau_match (float): Similarity threshold for matching (default: 0.6)
                          Objects with similarity > tau_match are considered matches
    """
    
    def __init__(
        self, 
        hidden_dim: int = 256, 
        embed_dim: int = 128, 
        beta: float = 0.2,
        tau_match: float = 0.6
    ):
        super().__init__()
        
        # =================================================================
        # COMPONENT 1: EMBEDDING HEAD
        # =================================================================
        # This is a 2-layer MLP that projects object tokens into an embedding space
        # where similar objects have similar embeddings across frames.
        #
        # Why 2 layers? 
        # - First layer learns useful features
        # - Second layer refines them for temporal matching
        #
        # Architecture: hidden_dim → embed_dim → ReLU → embed_dim → LayerNorm
        # =================================================================
        
        self.embed_head = nn.Sequential(
            # First linear layer: project from VITA's token dimension to embedding dimension
            nn.Linear(hidden_dim, embed_dim),
            
            # ReLU activation: introduces non-linearity
            nn.ReLU(),
            
            # Second linear layer: refine the embedding
            nn.Linear(embed_dim, embed_dim),
            
            # LayerNorm: stabilizes training and normalizes features
            nn.LayerNorm(embed_dim)
        )
        
        # =================================================================
        # COMPONENT 2: HYPERPARAMETERS
        # =================================================================
        
        # Beta: Controls how quickly memory adapts to new observations
        # Formula: μ_k ← (1-β)μ_k + β*e_t
        # - β=0.2 means 20% new, 80% old (gradual adaptation)
        # - β=0.5 means 50% new, 50% old (faster adaptation)
        # - β=0.1 means 10% new, 90% old (very stable)
        self.beta = beta
        
        # Tau: Similarity threshold for considering objects as matches
        # - Values range from -1 (opposite) to 1 (identical)
        # - tau=0.6 means objects need 60% similarity to match
        # - Lower = more lenient matching, higher = stricter matching
        self.tau_match = tau_match
        
        # =================================================================
        # COMPONENT 3: MEMORY BANK
        # =================================================================
        # This dictionary stores the "canonical" embedding for each tracked object.
        # 
        # Structure: {track_id: embedding_tensor}
        # - track_id: Unique integer ID for each object (0, 1, 2, ...)
        # - embedding_tensor: The averaged embedding of this object over time
        #
        # Example:
        # {
        #   0: tensor([0.5, 0.3, -0.2, ...]),  # Dog
        #   1: tensor([0.1, 0.8, 0.4, ...]),   # Cat
        #   2: tensor([-0.3, 0.6, 0.1, ...])   # Person
        # }
        # =================================================================
        
        self.memory_bank: Dict[int, torch.Tensor] = {}
        
        # Next available ID for new objects
        # Starts at 0 and increments each time a new object appears
        self.next_id = 0
        
        # Store embedding dimension for later use
        self.embed_dim = embed_dim
    
    def compute_embeddings(self, object_tokens: torch.Tensor) -> torch.Tensor:
        """
        Convert object tokens to normalized embeddings.
        
        This method:
        1. Passes tokens through the 2-layer MLP
        2. L2-normalizes the output so all embeddings have unit length
        
        Why normalize?
        - Makes cosine similarity computation simple (just dot product)
        - Ensures scale doesn't affect matching
        - Standard practice in metric learning
        
        Args:
            object_tokens: Shape [N, hidden_dim]
                N = number of objects detected in current frame
                hidden_dim = dimension of VITA's object tokens (typically 256)
        
        Returns:
            embeddings: Shape [N, embed_dim]
                Normalized embeddings (each has L2 norm = 1)
        
        Example:
            Input:  [[1.5, 2.3, ...], [0.8, 1.2, ...]]  # 2 objects
            Output: [[0.54, 0.84, ...], [0.55, 0.83, ...]]  # normalized
        """
        # Pass through embedding head
        embeddings = self.embed_head(object_tokens)  # [N, embed_dim]
        
        # L2 normalize: each embedding vector will have length 1
        # This makes cosine similarity = dot product
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        
        return embeddings
    
    def compute_similarity_matrix(
        self, 
        curr_embeds: torch.Tensor, 
        prev_embeds: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute pairwise cosine similarity between current and previous embeddings.
        
        Cosine similarity measures how similar two vectors are:
        - 1.0 = identical direction (perfect match)
        - 0.0 = perpendicular (no similarity)
        - -1.0 = opposite direction (very different)
        
        Args:
            curr_embeds: Shape [N, embed_dim] - Current frame objects
            prev_embeds: Shape [M, embed_dim] - Previous frame objects (from memory)
        
        Returns:
            similarity_matrix: Shape [N, M]
                Entry [i,j] = similarity between current object i and previous object j
        
        Example:
            curr_embeds: 3 objects
            prev_embeds: 2 objects in memory
            
            Output: [[0.9, 0.2],    # Object 0 matches well with memory[0]
                     [0.3, 0.8],    # Object 1 matches well with memory[1]
                     [0.1, 0.1]]    # Object 2 is new (low similarity)
        """
        # Matrix multiplication: [N, D] @ [D, M] = [N, M]
        # Since embeddings are normalized, this gives cosine similarity
        similarity_matrix = torch.mm(curr_embeds, prev_embeds.T)
        
        return similarity_matrix
    
    def hungarian_matching(
        self, 
        curr_embeds: torch.Tensor, 
        prev_embeds: torch.Tensor,
        prev_ids: List[int]
    ) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
        """
        Find optimal matching between current objects and memory using Hungarian algorithm.
        
        The Hungarian algorithm solves the assignment problem:
        "Given N workers and M jobs, assign each worker to at most one job
         to maximize total productivity"
        
        In our case:
        - Workers = current frame objects
        - Jobs = objects in memory
        - Productivity = similarity
        
        Why Hungarian algorithm?
        - Guarantees globally optimal assignment
        - Ensures 1-to-1 matching (no duplicate IDs)
        - Efficient O(n³) complexity
        
        Args:
            curr_embeds: [N, D] current frame embeddings
            prev_embeds: [M, D] memory embeddings
            prev_ids: List of M track IDs corresponding to prev_embeds
        
        Returns:
            matches: List of (curr_idx, mem_idx) tuples for matched objects
            similarity_matrix: [N, M] similarity scores
        
        Example:
            Current frame: 3 objects [Dog, Cat, Person]
            Memory: 2 objects [Dog_id=0, Cat_id=1]
            
            Similarity matrix:
                     Dog(0)  Cat(1)
            Dog      [0.95,  0.10]
            Cat      [0.15,  0.88]
            Person   [0.20,  0.25]
            
            Hungarian finds:
            - Match Dog(current) ↔ Dog(memory_id=0)  [similarity=0.95]
            - Match Cat(current) ↔ Cat(memory_id=1)  [similarity=0.88]
            - Person is unmatched (will get new ID)
            
            Output: [(0, 0), (1, 1)]  # (curr_idx, mem_idx) pairs
        """
        # Compute similarity matrix
        similarity_matrix = self.compute_similarity_matrix(curr_embeds, prev_embeds)
        
        # Convert similarity to cost (Hungarian minimizes cost)
        # Higher similarity → Lower cost
        cost_matrix = -similarity_matrix.detach().cpu().numpy()
        
        # Run Hungarian algorithm
        # Returns: row_ind (current object indices), col_ind (memory indices)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Filter matches by threshold
        # Only keep matches with similarity > tau_match
        matches = []
        for curr_idx, mem_idx in zip(row_ind, col_ind):
            similarity = similarity_matrix[curr_idx, mem_idx].item()
            
            if similarity > self.tau_match:
                # Good match! Associate current object with this memory ID
                matches.append((curr_idx, mem_idx))
            # If similarity < threshold, object is considered new
        
        return matches, similarity_matrix
    
    def update_memory(self, track_id: int, embedding: torch.Tensor):
        """
        Update memory bank with new observation using exponential moving average.
        
        Formula: μ_k ← (1-β)μ_k + β*e_t
        
        This smoothly updates the memory embedding for an object:
        - Old memory gets weight (1-β) = 0.8
        - New observation gets weight β = 0.2
        
        Why EMA?
        - Robust to noise (doesn't overreact to one bad frame)
        - Adapts to appearance changes (object turning, lighting)
        - Computationally efficient (no need to store all past frames)
        
        Args:
            track_id: The object's unique ID
            embedding: New embedding observation for this object
        
        Example:
            Old memory for Dog(id=3): [0.5, 0.3, 0.2]
            New observation:          [0.6, 0.4, 0.1]
            
            Updated memory = 0.8 * [0.5, 0.3, 0.2] + 0.2 * [0.6, 0.4, 0.1]
                          = [0.52, 0.32, 0.18]
        """
        if track_id in self.memory_bank:
            # Update existing memory with EMA
            self.memory_bank[track_id] = (
                (1 - self.beta) * self.memory_bank[track_id] + 
                self.beta * embedding.detach()  # detach to avoid backprop through memory
            )
        else:
            # Initialize new object in memory
            self.memory_bank[track_id] = embedding.detach()
    
    def associate_frame(
        self, 
        curr_tokens: torch.Tensor
    ) -> Tuple[List[int], torch.Tensor]:
        """
        Associate objects in current frame with track IDs.
        
        This is the main method that brings everything together:
        1. Compute embeddings for current objects
        2. Match with memory bank
        3. Assign consistent IDs
        4. Update memory
        
        Process:
        - Matched objects → keep their old ID
        - Unmatched objects → get new ID
        
        Args:
            curr_tokens: [N, hidden_dim] - Object tokens from VITA for current frame
        
        Returns:
            track_ids: List of N integers - Track ID for each object
            curr_embeds: [N, embed_dim] - Computed embeddings (useful for loss)
        
        Example Timeline:
            Frame 1: [Dog, Cat]
            - Memory empty
            - Assign: Dog→ID=0, Cat→ID=1
            - Store in memory
            
            Frame 2: [Dog, Cat, Person]
            - Compute embeddings
            - Match: Dog→ID=0 (similarity=0.92), Cat→ID=1 (similarity=0.87)
            - New: Person→ID=2
            - Update memory for Dog and Cat
            - Add Person to memory
            
            Frame 3: [Cat, Person]
            - Dog disappeared (that's ok)
            - Match: Cat→ID=1, Person→ID=2
            - IDs stay consistent!
        """
        # Step 1: Compute embeddings for current frame objects
        curr_embeds = self.compute_embeddings(curr_tokens)  # [N, embed_dim]
        N = curr_embeds.shape[0]
        
        # Handle first frame (empty memory)
        if len(self.memory_bank) == 0:
            # No previous objects → all objects are new
            track_ids = list(range(N))
            
            # Initialize memory with all objects
            for i, emb in enumerate(curr_embeds):
                self.memory_bank[i] = emb.detach()
            
            self.next_id = N
            return track_ids, curr_embeds
        
        # Step 2: Prepare memory for matching
        # Extract IDs and embeddings from memory bank
        prev_ids = list(self.memory_bank.keys())
        prev_embeds = torch.stack([self.memory_bank[i] for i in prev_ids])
        
        # Step 3: Find optimal matching using Hungarian algorithm
        matches, sim_matrix = self.hungarian_matching(
            curr_embeds, prev_embeds, prev_ids
        )
        
        # Step 4: Assign track IDs
        track_ids = [-1] * N  # Initialize with -1 (unassigned)
        
        # Assign IDs to matched objects
        for curr_idx, mem_idx in matches:
            track_id = prev_ids[mem_idx]
            track_ids[curr_idx] = track_id
            
            # Update memory with new observation
            self.update_memory(track_id, curr_embeds[curr_idx])
        
        # Assign new IDs to unmatched objects
        for i in range(N):
            if track_ids[i] == -1:  # Unmatched object
                # This is a new object that just appeared
                track_ids[i] = self.next_id
                
                # Add to memory
                self.memory_bank[self.next_id] = curr_embeds[i].detach()
                
                self.next_id += 1
        
        return track_ids, curr_embeds
    
    def reset(self):
        """
        Reset memory bank for a new video sequence.
        
        Call this at the start of each new video to clear the memory
        from the previous video.
        
        Why reset?
        - Different videos have different objects
        - IDs should start fresh for each video
        - Prevents memory from growing unbounded
        """
        self.memory_bank = {}
        self.next_id = 0
    
    def get_memory_size(self) -> int:
        """Return number of objects currently in memory."""
        return len(self.memory_bank)
    
    def forward(self, object_tokens: torch.Tensor) -> Tuple[List[int], torch.Tensor]:
        """
        Forward pass (alias for associate_frame for nn.Module compatibility).
        
        Args:
            object_tokens: [N, hidden_dim] - Object tokens from VITA
        
        Returns:
            track_ids: List of track IDs
            embeddings: Computed embeddings
        """
        return self.associate_frame(object_tokens)


# =============================================================================
# HELPER FUNCTION FOR COMPUTING TEMPORAL CONSISTENCY LOSS
# =============================================================================

def temporal_consistency_loss(
    embeds_t: torch.Tensor,
    embeds_t1: torch.Tensor,
    track_ids_t: List[int],
    track_ids_t1: List[int],
    margin: float = 0.3
) -> torch.Tensor:
    """
    Compute contrastive loss to enforce temporal consistency.
    
    This loss encourages:
    - Same object in consecutive frames → similar embeddings
    - Different objects → dissimilar embeddings
    
    Loss = Positive Loss + Negative Loss
    
    Positive pairs: Same object in frame t and t+1
        Loss = 1 - cosine_similarity (minimize distance)
    
    Negative pairs: Different objects
        Loss = max(0, cosine_similarity - margin) (maximize distance beyond margin)
    
    Args:
        embeds_t: [N, D] embeddings at frame t
        embeds_t1: [M, D] embeddings at frame t+1
        track_ids_t: Track IDs at frame t
        track_ids_t1: Track IDs at frame t+1
        margin: Minimum distance for negative pairs (default: 0.3)
    
    Returns:
        loss: Scalar tensor
    
    Example:
        Frame t:   [Dog(id=0), Cat(id=1)]
        Frame t+1: [Dog(id=0), Person(id=2)]
        
        Positive pairs:
        - Dog(t) ↔ Dog(t+1): similarity should be high → loss low
        
        Negative pairs:
        - Dog(t) ↔ Person(t+1): similarity should be < 0.3 → loss if > 0.3
        - Cat(t) ↔ Dog(t+1): similarity should be < 0.3
        - Cat(t) ↔ Person(t+1): similarity should be < 0.3
    """
    loss = 0.0
    count = 0
    
    # Positive pairs: same object in consecutive frames
    for i, id_t in enumerate(track_ids_t):
        if id_t in track_ids_t1:
            j = track_ids_t1.index(id_t)
            
            # Encourage high similarity
            similarity = F.cosine_similarity(
                embeds_t[i:i+1], embeds_t1[j:j+1]
            )
            loss += (1 - similarity)
            count += 1
    
    # Negative pairs: different objects
    for i in range(len(embeds_t)):
        for j in range(len(embeds_t1)):
            if track_ids_t[i] != track_ids_t1[j]:
                # Encourage low similarity (with margin)
                similarity = F.cosine_similarity(
                    embeds_t[i:i+1], embeds_t1[j:j+1]
                )
                loss += F.relu(similarity - margin)
                count += 1
    
    # Average loss
    if count > 0:
        loss = loss / count
    
    return loss
