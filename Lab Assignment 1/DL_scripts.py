import torch

def initialize(self) -> None:
    for x in range(1, len(self.layer_sizes)):
        bound = np.sqrt(6 / (self.layer_sizes[x - 1] + self.layer_sizes[x]))
        self.weights.append(torch.empty(self.layer_sizes[x - 1], self.layer_sizes[x]).uniform_(-bound, bound))
        self.biases.append(torch.zeros(self.layer_sizes[x]))

    return


def forward(self, x: torch.tensor) -> torch.tensor:
    self.features = [x]

    for i in range(0, len(self.weights)):
        x = torch.matmul(x, self.weights[i]) + self.biases[i]
        x = self.activation_function.forward(x)
        self.features.append(x)

    return x


def backward(self, delta: torch.tensor) -> None:
    for i in range(self.num_layers - 1, -1, -1):

        if i != self.num_layers - 1:
            delta = self.activation_function.backward(delta, self.features[i + 1])

        weights_gradients = torch.matmul(self.features[i].T, delta)
        biases_gradients = torch.sum(delta, dim=0)
        delta = torch.matmul(delta, self.weights[i].T)
        self.weights[i] -= self.learning_rate * weights_gradients
        self.biases[i] -= self.learning_rate * biases_gradients

    return





class ReLU():
    def forward(x: torch.tensor) -> torch.tensor:
        return torch.where((x > 0), x, torch.zeros_like(x))

    def backward(delta: torch.tensor, x: torch.tensor) -> torch.tensor:
        return delta * torch.where((x > 0), 1 + torch.zeros_like(x), torch.zeros_like(x))


class LeakyReLU():
    def forward(x: torch.tensor) -> torch.tensor:
        return torch.where((x > x * 0.1), x, x * 0.1)

    def backward(delta: torch.tensor, x: torch.tensor) -> torch.tensor:
        return delta * torch.where((x > x * 0.1), 1 + torch.zeros_like(x), 0.1 + torch.zeros_like(x))