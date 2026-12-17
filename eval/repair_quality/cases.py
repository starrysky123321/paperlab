"""Small, synthetic scientific Python repairs. First input is public, others held out."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    spec: str
    broken: str
    reference: str
    inputs: list


CASES = [
    Case(
        "mean",
        "Arithmetic mean",
        "sum(x)",
        "sum(x)/len(x)",
        [[1, 3], [2, 4, 9], [-5, 1]],
    ),
    Case(
        "variance",
        "Population variance",
        "sum(t*t for t in x)/len(x)",
        "sum((t-sum(x)/len(x))**2 for t in x)/len(x)",
        [[1, 3], [5], [-2, 0, 2]],
    ),
    Case(
        "median",
        "Median for odd and even lengths",
        "sorted(x)[len(x)//2]",
        "statistics.median(x)",
        [[4, 1], [5, 3, 9], [1, 6, 2, 4]],
    ),
    Case(
        "rms",
        "Root mean square",
        "math.sqrt(sum(t*t for t in x))",
        "math.sqrt(sum(t*t for t in x)/len(x))",
        [[3, 4], [2, 2], [-1, 3, 2]],
    ),
    Case(
        "norm",
        "Euclidean norm",
        "sum(abs(t) for t in x)",
        "math.sqrt(sum(t*t for t in x))",
        [[3, 4], [-1, 2, 3], [0, 0]],
    ),
    Case(
        "l1",
        "Manhattan norm",
        "abs(sum(x))",
        "sum(map(abs,x))",
        [[-3, 2], [1, -2, 4], [-5]],
    ),
    Case(
        "argmax",
        "Index of first maximum, zero based",
        "max(x)",
        "x.index(max(x))",
        [[1, 7, 4], [-1, -1, 0], [4, 4, 2]],
    ),
    Case(
        "energy",
        "Sum of squared samples",
        "sum(x)**2",
        "sum(t*t for t in x)",
        [[2, 3], [-2, 2], [1, 3, 2]],
    ),
    Case(
        "moving",
        "Mean of last three samples or all if fewer",
        "sum(x[-3:])/len(x)",
        "statistics.mean(x[-3:])",
        [[1, 2, 3, 4], [7, 9], [4, 5, 1, 3, 8]],
    ),
    Case(
        "positive",
        "Fraction of strictly positive values",
        "sum(t>=0 for t in x)/len(x)",
        "sum(t>0 for t in x)/len(x)",
        [[0, 1], [-1, 0, 2, 2], [0]],
    ),
    Case(
        "logsumexp",
        "Numerically stable natural log of sum of exponentials",
        "math.log(sum(math.exp(t) for t in x))",
        "max(x)+math.log(sum(math.exp(t-max(x)) for t in x))",
        [[1000, 1001], [-900, -901], [0, 0]],
    ),
    Case(
        "entropy",
        "Shannon entropy in bits, zero terms contribute zero",
        "-sum(p*math.log(p) for p in x)",
        "-sum(p*math.log2(p) for p in x if p)",
        [[0.5, 0.5], [0, 1], [0.25, 0.25, 0.5]],
    ),
    Case(
        "geomean",
        "Geometric mean of positive samples",
        "math.prod(x)/len(x)",
        "math.prod(x)**(1/len(x))",
        [[1, 9], [1, 2, 4], [5]],
    ),
    Case(
        "harmonic",
        "Harmonic mean of positive samples",
        "1/sum(1/t for t in x)",
        "statistics.harmonic_mean(x)",
        [[2, 4], [1, 2, 4], [3, 3]],
    ),
    Case(
        "dot",
        "Dot product of two equal length vectors",
        "sum(x[0])*sum(x[1])",
        "sum(a*b for a,b in zip(*x))",
        [[[2, 3], [1, 4]], [[1, -2, 3], [0, 2, 1]], [[2], [3]]],
    ),
    Case(
        "mse",
        "Mean squared error of two equal length vectors",
        "sum((a-b)**2 for a,b in zip(*x))",
        "sum((a-b)**2 for a,b in zip(*x))/len(x[0])",
        [[[1, 2], [2, 4]], [[0, 0, 1], [1, 3, 1]], [[5], [3]]],
    ),
    Case(
        "accuracy",
        "Fraction of matching labels in two equal length vectors",
        "sum(a==b for a,b in zip(*x))",
        "sum(a==b for a,b in zip(*x))/len(x[0])",
        [[[0, 1], [0, 1]], [[1, 2, 3], [0, 2, 1]], [[1], [0]]],
    ),
    Case(
        "f1",
        "F1 given [precision, recall], zero for two zeros",
        "sum(x)/2",
        "2*x[0]*x[1]/sum(x) if sum(x) else 0",
        [[0.5, 1], [0, 0], [0.4, 0.8]],
    ),
    Case(
        "slope",
        "Slope of least squares line with intercept for x positions starting at zero and y values given",
        "(x[-1]-x[0])/len(x)",
        "statistics.linear_regression(range(len(x)),x).slope",
        [[2, 4, 6], [0, 3, 2, 8], [1, -2]],
    ),
    Case(
        "auc",
        "Trapezoidal integral of equally spaced samples with step 1",
        "sum(x)",
        "sum(x)-(x[0]+x[-1])/2",
        [[1, 2, 3], [3, 5], [2, 3, 4, 6]],
    ),
]
