# data_generation.py
import numpy as np

def generate_synthetic_network_data(n_samples=1000, img_size=28):
    """
    Generate synthetic network traffic data for cybersecurity classification.
    Returns:
    - X: (2*n_samples, img_size, img_size, 1)
    - y: labels (0=normal, 1=attack)
    """
    np.random.seed(42)
    
    # Normal traffic
    normal_traffic = []
    for _ in range(n_samples):
        base = np.random.randn(img_size, img_size) * 0.3
        x = np.linspace(0, 4*np.pi, img_size)
        y_grid = np.linspace(0, 4*np.pi, img_size)
        Xg, Yg = np.meshgrid(x, y_grid)
        periodic = 0.5 * np.sin(Xg) * np.cos(Yg)
        normal_traffic.append(base + periodic)
    normal_traffic = np.array(normal_traffic)
    
    # Attack traffic
    attack_traffic = []
    for _ in range(n_samples):
        base = np.random.randn(img_size, img_size) * 0.8
        spikes = np.random.random((img_size,img_size)) > 0.95
        base[spikes] += np.random.randn(spikes.sum()) * 3.0
        attack_traffic.append(base)
    attack_traffic = np.array(attack_traffic)
    
    # Combine
    X = np.concatenate([normal_traffic, attack_traffic], axis=0)
    y = np.concatenate([np.zeros(n_samples), np.ones(n_samples)], axis=0)
    
    # Reshape for CNN
    X = X.reshape(-1, img_size, img_size, 1)
    X = (X - X.mean()) / (X.std() + 1e-7)
    
    # Shuffle
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    
    print(f"Dataset generated: {X.shape[0]} samples, {X.shape[1]}x{X.shape[2]} features")
    print(f"Normal: {(y==0).sum()}, Attack: {(y==1).sum()}")
    
    return X, y
