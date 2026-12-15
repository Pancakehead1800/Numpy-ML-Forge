""" Adaptive Moment Weight Decay Gradient Descent """

class SGD:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, gamma=0.01):
        # Hyperparameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.gamma = gamma

        # States
        self.m = None
        self.v = None
        self.t = None

    def step(self, parameters, gradients):
        pass