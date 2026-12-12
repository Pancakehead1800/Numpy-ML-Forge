# NumPy ML Forge

### Intro

In this repo, I implement algorithms I learned from taking **Math 5465 - Mathematics of Machine Learning and Data Analysis 1** at the University of Minnesota (Fall 2026). The algorithms are all built by me in pure `numpy`. I wanted to understand how the math became code, from describing the steps of choosing principal components to (painfully) computing gradients used for backpropogation.

### The Algorithms

**Preprocessing Algorithms**
1. **Principal Component Analysis (PCA):** this is a dimension reduction algorithm that keeps only dimensions that preserve the total variance from the original dataset. Those principal directions turn out to be the top singular vectors of the data matrix $X$. Specifically, I centered the data matrix $X$ and chose the top right singular vectors until at least 95% of the original variance was achieved (which gave 153 PCA dimensions).
2. **Linear Discriminant Analysis (LDA):** this is alos a dimension reduction algorithm that reduces the feature dimension to, at most, $c-1$, where $c$ is the number of classes. This is done by considering the *in-between* variance between classes and *within* variances in the classes themselves, where we wish to *minimize within variance* and *maximize between variance*.

**Classification Algorithms**
1. **$k$-Nearest Neighbors:** This algorithm is arguably the most simple. Taking only $k \in \mathrm{N}$ as a parameter, it labels a new point $x$ by taking the weighted average of the $k$ nearest training data points. Each of the $k$ nearest training points votes for its class, and closer points get a larger vote.
2. **One-vs-Rest Support Vector Machine (SVM):** This is a more complicated algorithm, but has many resources describing it. Essentially, the algorithm creates $c$ different binary classifiers, where $c$ is the number of classes, and each classifier gives a score to $x$ based on how strongly $x$ should be in that class. The main SVM predicts $x$ to be in the class that gave the highest score for that class's classifier.
3. **Feedforward Neural Network:** Each hidden layer takes the output $a$ of the previous layer, computes $Wa+b$, and applies an activation function. The final layer uses softmax to turn its scores into class probabilities. The harder part for me was training it. I implemented backpropagation by working backward through the layers and using the chain rule to figure out how each weight and bias affects the loss.

**Clustering Algorithms**

1. **$k$-Means:** The idea is to represent a dataset using just $k$ centers. I start by choosing $k$ random training points as centers, assign each point to its nearest center, and move each center to the mean of its assigned points. I repeat those two steps. To use the clusters for digit recognition, I label each cluster with the most common digit among its training points.

### Testing my Implementations

**Testing on MNIST**

In [main.ipynb](main.ipynb), I compare these algorithms on handwritten digits. One question I wanted to explore was how much information I could keep while using fewer than the original 784 pixel values. In the saved run, PCA kept 95% of the training variance with just 153 components. Using those components, my one-vs-rest SVM correctly classified 91.08% of 8,400 held-out digits.

### Notes & Summaries

**Convetions I tried to use**
1. `fit(X,y)` Learn from data (Supervised models).
2. `predict(X)` Generate predictions (Classifiers and regressors).
3. `transform(X)` Transform input data (Transformers, like PCA).
4. `evaluate(X, y)` Evaluate model (Supervised models).

**TODO:**
1. **Linear Regression** with *Lasso* (ISTA, Coordinate Descent) and *Ridge* (with SVD speed-ups) regularizors
2. **Kernel Methods** (mainly to the **SVM**)
3. More Gradient Descent methods (idk if i can generalize them tho, so they might be individual implementations)
4. **Decision Trees** (we never learned about them, but I think they're pretty commonly used)



**Résumé Description**

**NumPy ML Forge | Python, NumPy, Matplotlib**
- Implemented six machine learning algorithms in NumPy, including distance-weighted *k-NN*, a one-vs-rest *SVM*, a feedforward *neural network* with mini-batch backpropagation, k-means, *PCA*, and *LDA*.
- Achieved **97.24%** accuracy on 8,400 held-out MNIST digits with PCA and 4-nearest neighbors, improving on the **97.02%** raw-pixel baseline while reducing the input from **784 features to 153**.