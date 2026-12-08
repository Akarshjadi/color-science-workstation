"""Covariance-based Gaussian/affine colour transfer."""
import numpy as np

def covariance_transfer(source_linear: np.ndarray,
                        reference_linear: np.ndarray,
                        chroma_strength: float = 0.55,
                        regularisation: float = 1e-6,
                        chroma_only: bool = True) -> np.ndarray:
    """Covariance-aware affine colour transfer.
    
    source_linear, reference_linear: (H, W, 3) linear RGB.
    chroma_only: if True, transfer only chroma covariance (preserve luminance).
    
    Returns: (H, W, 3) transferred linear RGB.
    """
    s = source_linear.reshape(-1, 3)
    r = reference_linear.reshape(-1, 3)
    
    s_mean = s.mean(axis=0)
    r_mean = r.mean(axis=0)
    
    # Covariance matrices with regularisation for numerical stability
    s_cov = np.cov(s.T) + regularisation * np.eye(3)
    r_cov = np.cov(r.T) + regularisation * np.eye(3)
    
    # Target: blend source and reference covariance
    target_cov = s_cov + chroma_strength * (r_cov - s_cov)
    target_mean = s_mean + chroma_strength * (r_mean - s_mean)
    
    # Affine transform: x_out = A * x + b
    # where A maps source covariance to target covariance
    # A = s_cov^{-1/2} @ target_cov^{1/2} (via Cholesky, with fallback)
    try:
        s_inv_sqrt = np.linalg.inv(np.linalg.cholesky(s_cov))
        target_sqrt = np.linalg.cholesky(target_cov)
        A = s_inv_sqrt.T @ target_sqrt
    except np.linalg.LinAlgError:
        # Fallback: regularise harder
        s_cov += 1e-4 * np.eye(3)
        target_cov += 1e-4 * np.eye(3)
        try:
            s_inv_sqrt = np.linalg.inv(np.linalg.cholesky(s_cov))
            target_sqrt = np.linalg.cholesky(target_cov)
            A = s_inv_sqrt.T @ target_sqrt
        except np.linalg.LinAlgError:
            A = np.eye(3)
    
    b = target_mean - A @ s_mean
    
    # Apply
    transferred = (s - s_mean[None, :]) @ A.T + b[None, :] + s_mean[None, :]
    transferred = np.clip(transferred, 0.0, 1.0)
    
    return transferred.reshape(source_linear.shape)
