# From a derivative to a neural network

Run these commands from the Veyra project directory after following the [installation instructions](../README.md). The examples run on a CPU. Each program starts fresh, so you can change one file and rerun it to see the effect.

## 1. Differentiate a function

```sh
python -m veyra examples/hello.vey
```

[hello.vey](../examples/hello.vey) computes the sum of squares. Its derivative at a number `x` is `2 * x`. The same formula applies to each component of a vector.

```veyra
fn energy(x) {
    return sum(x * x)
}

print(grad(energy, 3))
print(grad(energy, [2, -3, 0.5]))
```

You should see a slope of 6 and a gradient of `[4, -6, 1]`. The gradient has the same shape as the input. The function passed to `grad` must return a scalar, which is why `energy` sums the squares.

Try changing `x * x` to `x * x * x`. The new slope at 3 is 27. The original assertion in the example will catch the change. Update the expected vector to `[12, 27, 0.75]` and rerun.

## 2. Fit a line

```sh
python -m veyra examples/linear.vey
```

[linear.vey](../examples/linear.vey) fits five observations. It uses `let` for fixed data and `param` for the two numbers that training should learn.

```veyra
param slope = 0
param intercept = 0

fn predict(input) {
    return input * slope + intercept
}

for epoch in 0..30 {
    let loss = mse(predict(x), y)
    step loss by 0.25
}
```

Each pass computes the mean squared error on all five points. The `step` statement calculates both derivatives and subtracts 0.25 times each derivative from its parameter. The next pass recomputes the loss with the updated values. The upper bound is exclusive, so this loop takes 30 steps.

The slope approaches 3 and the intercept approaches −1. The program also checks a point outside the training range. At `x = 4`, the prediction should be 11.

## 3. Learn XOR

```sh
python -m veyra examples/xor.vey
```

[XOR](../examples/xor.vey) asks whether two bits differ. No straight line separates the matching pairs from the mismatches in the plane. A hidden layer gives the model a nonlinear transformation to learn.

```veyra
param w1: [2, 8] = randn(2, 8) * 0.7
param b1: [8] = zeros(8)
param w2: [8, 2] = randn(8, 2) * 0.5
param b2: [2] = zeros(2)

fn logits(x) {
    let hidden = tanh(x @ w1 + b1)
    return hidden @ w2 + b2
}
```

The shape after each parameter name declares its expected dimensions. Read the matrix products from left to right.

| Expression | Shape | Meaning |
| --- | --- | --- |
| `bits` | 4 × 2 | Four pairs of bits |
| `bits @ w1` | 4 × 8 | Eight features per pair |
| `tanh(bits @ w1 + b1)` | 4 × 8 | A bias shared across rows, then a nonlinear activation |
| `hidden @ w2 + b2` | 4 × 2 | Scores for “equal” and “different” |

Feed the raw scores to `cross_entropy`, which handles normalization. To inspect class probabilities yourself, add `print(softmax(scores))` after the example defines `scores`.

With the default seed, loss starts around 0.72 and falls to about 0.020 after 200 updates. The predicted class indices are `[0, 1, 1, 0]`. This checks that training can fit all four input pairs. All four were used during training.

**Experiment with Adam.** In a copy of the file, replace `step loss by 0.5` with `step loss by 0.03 using adam`. Adam adapts the update using a history of gradients. With the same seed and this learning rate, the final loss is about 0.0011. Compare the printed checkpoints at epochs 50, 100 and 150.

### How a bias is shared across rows

In `bits @ w1 + b1`, each feature gets its own bias. To see how that works with three features, run this from the project root:

```sh
python -m veyra -e '
let x = [[1, 2, 3], [4, 5, 6]]
let bias = [10, 20, 30]
let y = x + bias
print(shape(x))
print(shape(bias))
print(shape(y))
print(y)
assert(mse(y, [[11, 22, 33], [14, 25, 36]]) == 0)
'
```

The shapes are `[2, 3]`, `[3]` and `[2, 3]`. Broadcasting adds 10 to both entries in the first column, 20 to the second and 30 to the third. The assertion checks all six values against the result calculated by hand.

## 4. Run the trained network on a single pair

Choose an unused filename for the checkpoint. The following commands use `weights.json` in the current directory.

```sh
python -m veyra --save weights.json examples/xor.vey
python -m veyra --load weights.json examples/predict.vey
```

[predict.vey](../examples/predict.vey) declares the same four parameter names and shapes as the training script. Loading the checkpoint replaces their zero initializers with the learned values. The checkpoint contains parameter values only. The prediction script supplies the computation.

For the pair `[1, 0]`, the saved model assigns approximately 0.979 probability to class 1, “different.” Change the input to `[1, 1]` and rerun only the second command. The predicted class should switch to 0. Running without the checkpoint gives equal probabilities because all weights are zero.

## 5. Score measurements from a CSV file

```sh
python -m veyra --allow-read examples/sensors.vey
```

[sensors.vey](../examples/sensors.vey) reads [a synthetic CSV](../examples/sensors.csv) beside the script. The three numeric columns contain a sensor ID, a baseline temperature and a current temperature. The file has no header. The read flag enables CSV access for this run.

```veyra
let center = mean(baseline)
let spread = sqrt(mean((baseline - center) ** 2))
assert(spread > 0, "The baseline needs some variation")
let z = (current - center) / spread
```

Only the baseline determines the mean and standard deviation. This keeps the new readings from influencing their own threshold. The program scans the scores and uses a mutable `var` counter to count readings more than three standard deviations away. Expect one flag, sensor 108.

Try changing the reading 22.1 to 20.1 in a copy of the data beside a copy of the script. The flag count should drop to zero.

## 6. Test a classifier on new points

```sh
python -m veyra examples/spiral.vey
python -m veyra --seed 9 examples/spiral.vey
```

[spiral.vey](../examples/spiral.vey) generates three noisy spiral arms with 64 points each. The model sees only the two coordinates of each point. Its job is to identify which arm generated it. Two hidden layers with 16 units each feed three output scores.

The training set uses `(arange(64) + 0.25) / 64` to space points along each arm. After 120 Adam updates the program generates a **held-out test set** with an offset of 0.75 and fresh noise. Both sets list the arms in the same order, so the labels apply to both. Only the training coordinates enter the loss.

In a local run, seed 0 classified 192 of 192 new points correctly and seed 9 classified 186 of 192. These results measure performance on this particular synthetic task. The [acceptance test](../tests/test_examples.py) independently checks the trained weights on another 600 points with random radii and shuffled class order.

If you tune layer sizes or learning rates, use a separate validation sample to compare those choices. Keep the final test points unseen until you have chosen the model.
