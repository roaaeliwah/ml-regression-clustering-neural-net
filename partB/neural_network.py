import numpy as np

class NumpyMLP:
    """Fully connected network: ReLU hidden layers, softmax output.
    sizes: units per layer, e.g. [57, 64, 10]
    X and Y go in with one row per sample. Inside, samples are columns."""
    def  __init__(self, sizes, seed):
        self.sizes = sizes
        rng = np.random.default_rng(seed)

        self.W = []
        self.b = []
        # n_in: all layers except last, n_out: all layers except first
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # He initialization to prevent values from shrinking toward 0 or increasing greatly
            self.W.append(rng.normal(0, np.sqrt(2 / n_in), size=(n_out, n_in)))
            self.b.append(np.zeros((n_out, 1)))

    # Z[i] = W[i] * A[i-1] + b[i]
    def forward(self, X):
        self.Z = []
        self.A = [X.T]
        last = len(self.W) - 1

        for l in range(len(self.W)):
            Z = self.W[l] @ self.A[l] + self.b[l]
            A = softmax(Z) if l == last else relu(Z)
            self.Z.append(Z)
            self.A.append(A)

        return self.A[-1].T   # turn it back to one row of probs per sample and one column per genre

    # y -> actual labels
    def loss(self, P, Y):
        batch_len = Y.shape[0]
        return -np.sum(Y * np.log(P +1e-12)) / batch_len

    def backward(self, Y):
        batch_len = Y.shape[0]
        # entry: neurons in this layer × inputs to this layer
        dW = [None] * len(self.W)  # dj/dw, how each weight should change
        db = [None] * len(self.b)  # dj/db

        # output error
        dZ = self.A[-1] - Y.T
        for l in reversed(range(len(self.W))):
            # the current layer's error times the transposed input of that layer
            dW[l] = dZ @ self.A[l].T / batch_len
            db[l] = dZ.mean(axis=1, keepdims=True)

            if l > 0:
                dZ = (self.W[l].T @ dZ) * relu_deriv(self.Z[l - 1])
        return dW, db

    def update(self, dW, db, lr):
        for l in range(len(self.W)):
            self.W[l] -= lr * dW[l]
            self.b[l] -= lr * db[l]

    def predict(self, X):
        # returns class numbers (0-9), use classes[...] to get genre names
        return self.forward(X).argmax(axis=1)



# one Z matrix per layer of size (# neurons, # samples) 
def relu(Z):
    return np.maximum(0, Z)

def relu_deriv(Z):
    return (Z > 0).astype(float)

def softmax(Z):
    Z = Z - Z.max(axis=0, keepdims=True) 
    expZ = np.exp(Z)
    return expZ / expZ.sum(axis=0, keepdims=True)

