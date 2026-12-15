""" Momentum Gradient Descent """

class SGD:
    def __init__(self, lr=0.01, beta=0.9):
        # Hyperparameters
        self.lr = lr
        self.beta = beta

        # States
        self.velocity = None

    def step(self, parameters, gradients):
        pass