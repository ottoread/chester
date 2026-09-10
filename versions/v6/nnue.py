import numpy as np
from numba import njit, types

# Constants mapping the shallow architecture
MAX_PLY = 256
HALF_FEATURES = 256
BUCKETS = 8

@njit(nogil=True, fastmath=True)
def update_accumulator(
    acc: np.ndarray, 
    ply: int, 
    prev_ply: int, 
    added_features: np.ndarray, 
    removed_features: np.ndarray, 
    ft_weights: np.ndarray
):
    """
    Incrementally updates the feature transformer accumulator.
    ft_weights shape: (NUM_FEATURES, 256)
    """
    # Copy previous ply state
    acc[ply] = acc[prev_ply]
    
    # Subtract removed features
    for feature in removed_features:
        acc[ply, 0] -= ft_weights[feature]
        acc[ply, 1] -= ft_weights[feature]
        
    # Add new features
    for feature in added_features:
        acc[ply, 0] += ft_weights[feature]
        acc[ply, 1] += ft_weights[feature]

@njit(nogil=True, fastmath=True)
def nnue_forward_shallow(
    acc: np.ndarray,
    ply: int,
    side_to_move: int,
    bucket: int,
    psqt_us_term: int,
    psqt_them_term: int,
    out_weights: np.ndarray, # Shape: (8, 256)
    out_bias: np.ndarray     # Shape: (8,)
) -> int:
    """
    Computes the final evaluation using a single layer.
    Replaces the heavy L1/L2 matrix multiplications.
    """
    us, them = side_to_move, 1 - side_to_move
    s = np.int64(out_bias[bucket])

    for i in range(128):
        # Us pairwise activation (Clipped ReLU)
        v0 = np.int32(acc[ply, us, i])
        v0 = 0 if v0 < 0 else (255 if v0 > 255 else v0)
        v1 = np.int32(acc[ply, us, 128 + i])
        v1 = 0 if v1 < 0 else (255 if v1 > 255 else v1)
        s += np.int64((v0 * v1) >> 9) * np.int64(out_weights[bucket, i])

        # Them pairwise activation (Clipped ReLU)
        v2 = np.int32(acc[ply, them, i])
        v2 = 0 if v2 < 0 else (255 if v2 > 255 else v2)
        v3 = np.int32(acc[ply, them, 128 + i])
        v3 = 0 if v3 < 0 else (255 if v3 > 255 else v3)
        s += np.int64((v2 * v3) >> 9) * np.int64(out_weights[bucket, 128 + i])

    ls_score = (s * 600) // 16384
    psqt_score = ((psqt_us_term - psqt_them_term) >> 1) >> 4
    return int((ls_score + psqt_score) * 461) >> 10

class ShallowNNUE:
    def __init__(self, weight_path: str):
        """Loads quantized weights and initializes the accumulator stack."""
        data = np.load(weight_path)
        
        # Feature Transformer (Input -> 256)
        self.ft_weights = data['ft_weights'].astype(np.int16) 
        self.ft_bias = data['ft_bias'].astype(np.int16)
        
        # Shallow Output Layer (256 -> 1)
        self.out_weights = data['out_weights'].astype(np.int16)
        self.out_bias = data['out_bias'].astype(np.int32)
        
        # Accumulator stack: [ply][us/them][features]
        self.accumulator = np.zeros((MAX_PLY, 2, HALF_FEATURES), dtype=np.int16)
        
        # Initialize ply 0 with biases
        self.accumulator[0, 0, :] = self.ft_bias
        self.accumulator[1, 1, :] = self.ft_bias

    def evaluate(self, ply: int, side_to_move: int, bucket: int, psqt_us: int, psqt_them: int) -> int:
        """Called directly by the alpha-beta search at leaf nodes."""
        return nnue_forward_shallow(
            self.accumulator,
            ply,
            side_to_move,
            bucket,
            psqt_us,
            psqt_them,
            self.out_weights,
            self.out_bias
        )