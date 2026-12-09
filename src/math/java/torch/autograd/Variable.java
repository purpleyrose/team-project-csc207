package torch.autograd;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import torch.FastTensorFactory;
import torch.Tensor;
import torch.TensorFactory;

/**
 * A tensor that remembers how it was computed, so gradients can flow back
 * through it (reverse-mode automatic differentiation).
 *
 * <p>Every operation on a {@code Variable} returns a new {@code Variable} that
 * records its inputs and a small function that knows how to pass a gradient
 * back to them. Calling {@link #backward()} on a scalar result (such as a loss)
 * walks this graph from the end to the start and fills in {@link #grad()} for
 * every {@linkplain #parameter parameter} that contributed to it.</p>
 *
 * <p>Each operation only needs its own local derivative. Larger pieces such as
 * {@link #softmax}, {@link #layerNorm} and {@link #gelu} are built out of the
 * basic operations, so their gradients come for free.</p>
 */
public final class Variable {

    /** Creates the tensors that gradients are stored in. */
    private static final TensorFactory FACTORY = new FastTensorFactory();

    /** The value of this variable. */
    private final Tensor data;
    /** Whether gradients should flow into this variable. */
    private final boolean requiresGrad;
    /** The variables this one was computed from; empty for leaves. */
    private final Variable[] parents;
    /** Passes {@link #grad} on to the parents; {@code null} for leaves and constants. */
    private Runnable backwardStep;
    /** The gradient of the final result with respect to this variable, once computed. */
    private Tensor grad;

    private Variable(Tensor data, boolean requiresGrad, Variable... parents) {
        this.data = data;
        this.requiresGrad = requiresGrad;
        this.parents = parents;
    }

    // ----------------------------------------------------------------- leaves

    /**
     * Wraps a learnable tensor, such as a weight matrix. Gradients are
     * accumulated into it by {@link #backward()}.
     *
     * @param value the initial value
     * @return a variable that requires gradients
     */
    public static Variable parameter(Tensor value) {
        return new Variable(value, true);
    }

    /**
     * Wraps a fixed tensor, such as an input or an attention mask. No gradient
     * is computed for it.
     *
     * @param value the value
     * @return a variable that does not require gradients
     */
    public static Variable constant(Tensor value) {
        return new Variable(value, false);
    }

    /**
     * Returns the value of this variable.
     *
     * @return the tensor
     */
    public Tensor data() {
        return data;
    }

    /**
     * Returns the gradient computed by the last {@link #backward()} call.
     *
     * @return the gradient, with the same shape as {@link #data()}, or {@code null}
     *         if no gradient has reached this variable
     */
    public Tensor grad() {
        return grad;
    }

    /**
     * Returns whether gradients flow into this variable.
     *
     * @return {@code true} for parameters and anything computed from them
     */
    public boolean requiresGrad() {
        return requiresGrad;
    }

    /** Clears the gradient, ready for the next training step. */
    public void zeroGrad() {
        grad = null;
    }

    /**
     * Returns the shape of {@link #data()}.
     *
     * @return the shape
     */
    public int[] shape() {
        return data.shape();
    }

    /**
     * Returns the single value of a one-element variable, such as a loss.
     *
     * @return the value
     * @throws IllegalStateException if the variable has more than one element
     */
    public float item() {
        float[] values = data.toArray();
        if (values.length != 1) {
            throw new IllegalStateException("item() needs exactly one element, got shape "
                    + Arrays.toString(data.shape()) + ".");
        }
        return values[0];
    }

    // --------------------------------------------------------------- backward

    /**
     * Computes the gradient of this one-element result with respect to every
     * parameter it depends on. Gradients are added to any existing ones, so call
     * {@link #zeroGrad()} on the parameters between training steps.
     *
     * @throws IllegalStateException if this variable has more than one element
     */
    public void backward() {
        if (data.toArray().length != 1) {
            throw new IllegalStateException(
                    "backward() needs a one-element result such as a loss, got shape "
                    + Arrays.toString(data.shape()) + ".");
        }
        if (!requiresGrad) {
            return;
        }
        List<Variable> order = topologicalOrder();
        accumulate(FACTORY.ones(data.shape()));
        for (int i = order.size() - 1; i >= 0; i--) {
            Variable v = order.get(i);
            if (v.backwardStep != null && v.grad != null) {
                v.backwardStep.run();
            }
        }
        // Free the intermediate gradients; only leaves (parameters) keep theirs.
        for (Variable v : order) {
            if (v.parents.length > 0) {
                v.grad = null;
            }
        }
    }

    /**
     * Lists every variable this one depends on, each after all of its parents.
     * Iterative, so deep graphs cannot overflow the stack.
     */
    private List<Variable> topologicalOrder() {
        Set<Variable> visited = new HashSet<>();
        Deque<Variable> stack = new ArrayDeque<>();
        Deque<Integer> nextParent = new ArrayDeque<>();
        stack.push(this);
        nextParent.push(0);
        visited.add(this);
        List<Variable> order = new ArrayList<>();
        while (!stack.isEmpty()) {
            Variable v = stack.peek();
            int i = nextParent.pop();
            if (i < v.parents.length) {
                nextParent.push(i + 1);
                Variable p = v.parents[i];
                if (p.requiresGrad && visited.add(p)) {
                    stack.push(p);
                    nextParent.push(0);
                }
            } else {
                stack.pop();
                order.add(v);
            }
        }
        return order;
    }

    /**
     * Adds to this variable's gradient from outside a backward pass. Used by
     * {@link Parameter#addGrad(Tensor)} to combine gradients computed on other threads.
     *
     * @param incoming the gradient to add
     */
    void addToGrad(Tensor incoming) {
        accumulate(incoming);
    }

    /**
     * Adds an incoming gradient, first summing away any dimensions that were
     * broadcast in the forward pass.
     */
    private void accumulate(Tensor incoming) {
        if (!requiresGrad) {
            return;
        }
        Tensor g = sumToShape(incoming, data.shape());
        grad = grad == null ? g : grad.add(g);
    }

    /**
     * Undoes broadcasting: sums {@code g} down to {@code shape}. Broadcasting can
     * add leading dimensions and stretch size-1 dimensions, so both are summed away.
     */
    static Tensor sumToShape(Tensor g, int[] shape) {
        if (Arrays.equals(g.shape(), shape)) {
            return g;
        }
        while (g.rank() > shape.length) {
            int[] s = g.shape();
            g = g.sum(0).reshape(Arrays.copyOfRange(s, 1, s.length));
        }
        for (int axis = 0; axis < shape.length; axis++) {
            if (shape[axis] == 1 && g.shape()[axis] != 1) {
                g = g.sum(axis);
            }
        }
        return g;
    }

    /** Creates the result of an operation, recording its parents if gradients are needed. */
    private static Variable result(Tensor value, Variable... inputs) {
        boolean needsGrad = false;
        for (Variable in : inputs) {
            needsGrad |= in.requiresGrad;
        }
        return needsGrad ? new Variable(value, true, inputs) : new Variable(value, false);
    }

    /** Sets how this result passes its gradient back, if it needs gradients at all. */
    private Variable onBackward(Runnable step) {
        if (requiresGrad && parents.length > 0) {
            backwardStep = step;
        }
        return this;
    }

    // -------------------------------------------------------- elementwise ops

    /**
     * Adds two variables elementwise, with broadcasting.
     *
     * @param other the other operand
     * @return {@code this + other}
     */
    public Variable add(Variable other) {
        Variable out = result(data.add(other.data), this, other);
        return out.onBackward(() -> {
            this.accumulate(out.grad);
            other.accumulate(out.grad);
        });
    }

    /**
     * Adds a constant to every element.
     *
     * @param scalar the constant
     * @return {@code this + scalar}
     */
    public Variable add(float scalar) {
        Variable out = result(data.add(scalar), this);
        return out.onBackward(() -> this.accumulate(out.grad));
    }

    /**
     * Subtracts elementwise, with broadcasting.
     *
     * @param other the value to subtract
     * @return {@code this - other}
     */
    public Variable sub(Variable other) {
        Variable out = result(data.sub(other.data), this, other);
        return out.onBackward(() -> {
            this.accumulate(out.grad);
            other.accumulate(out.grad.mul(-1f));
        });
    }

    /**
     * Multiplies elementwise, with broadcasting.
     *
     * @param other the other operand
     * @return {@code this * other}
     */
    public Variable mul(Variable other) {
        Variable out = result(data.mul(other.data), this, other);
        return out.onBackward(() -> {
            this.accumulate(out.grad.mul(other.data));
            other.accumulate(out.grad.mul(this.data));
        });
    }

    /**
     * Multiplies every element by a constant.
     *
     * @param scalar the constant
     * @return {@code this * scalar}
     */
    public Variable mul(float scalar) {
        Variable out = result(data.mul(scalar), this);
        return out.onBackward(() -> this.accumulate(out.grad.mul(scalar)));
    }

    /**
     * Divides elementwise, with broadcasting.
     *
     * @param other the divisor
     * @return {@code this / other}
     */
    public Variable div(Variable other) {
        Variable out = result(data.div(other.data), this, other);
        return out.onBackward(() -> {
            this.accumulate(out.grad.div(other.data));
            // d(a/b)/db = -a / b^2 = -out / b
            other.accumulate(out.grad.mul(out.data).div(other.data).mul(-1f));
        });
    }

    /**
     * Applies {@code e^x} elementwise.
     *
     * @return {@code exp(this)}
     */
    public Variable exp() {
        Variable out = result(data.exp(), this);
        return out.onBackward(() -> this.accumulate(out.grad.mul(out.data)));
    }

    /**
     * Applies the natural logarithm elementwise.
     *
     * @return {@code log(this)}
     */
    public Variable log() {
        Variable out = result(data.log(), this);
        return out.onBackward(() -> this.accumulate(out.grad.div(this.data)));
    }

    /**
     * Applies {@code tanh} elementwise.
     *
     * @return {@code tanh(this)}
     */
    public Variable tanh() {
        Variable out = result(data.tanh(), this);
        // d tanh(x) / dx = 1 - tanh(x)^2
        return out.onBackward(() ->
                this.accumulate(out.grad.mul(out.data.mul(out.data).mul(-1f).add(1f))));
    }

    /**
     * Raises every element to a constant power.
     *
     * @param exponent the power
     * @return {@code this ^ exponent}
     */
    public Variable pow(float exponent) {
        Variable out = result(data.pow(exponent), this);
        return out.onBackward(() ->
                this.accumulate(out.grad.mul(this.data.pow(exponent - 1f).mul(exponent))));
    }

    /**
     * Takes the square root elementwise.
     *
     * @return {@code sqrt(this)}
     */
    public Variable sqrt() {
        Variable out = result(data.sqrt(), this);
        return out.onBackward(() -> this.accumulate(out.grad.div(out.data.mul(2f))));
    }

    // -------------------------------------------------------------- reductions

    /**
     * Sums along one axis, keeping it with size 1.
     *
     * @param axis the axis to sum
     * @return the sums
     */
    public Variable sum(int axis) {
        Variable out = result(data.sum(axis), this);
        // Every input element contributed once, so each gets the full gradient.
        return out.onBackward(() -> this.accumulate(FACTORY.zeros(data.shape()).add(out.grad)));
    }

    /**
     * Averages along one axis, keeping it with size 1.
     *
     * @param axis the axis to average
     * @return the means
     */
    public Variable mean(int axis) {
        return sum(axis).mul(1f / data.shape()[axis]);
    }

    /**
     * Sums every element into a single value.
     *
     * @return a one-element variable
     */
    public Variable sumAll() {
        return reshape(1, -1).sum(1);
    }

    // --------------------------------------------------------- linear algebra

    /**
     * Multiplies two matrices.
     *
     * @param other a matrix whose row count equals this matrix's column count
     * @return {@code this @ other}
     */
    public Variable matmul(Variable other) {
        Variable out = result(data.matmul(other.data), this, other);
        return out.onBackward(() -> {
            // For C = A B:  dA = dC B^T,  dB = A^T dC
            if (this.requiresGrad) {
                this.accumulate(out.grad.matmul(other.data.transpose(0, 1)));
            }
            if (other.requiresGrad) {
                other.accumulate(this.data.transpose(0, 1).matmul(out.grad));
            }
        });
    }

    /**
     * Swaps two dimensions.
     *
     * @param dim0 the first dimension
     * @param dim1 the second dimension
     * @return the transposed variable
     */
    public Variable transpose(int dim0, int dim1) {
        Variable out = result(data.transpose(dim0, dim1), this);
        return out.onBackward(() -> this.accumulate(out.grad.transpose(dim0, dim1)));
    }

    /**
     * Changes the shape without changing the elements.
     *
     * @param newShape the new shape; one dimension may be {@code -1}
     * @return the reshaped variable
     */
    public Variable reshape(int... newShape) {
        Variable out = result(data.reshape(newShape), this);
        return out.onBackward(() -> this.accumulate(out.grad.reshape(data.shape())));
    }

    /**
     * Takes the elements {@code start} (inclusive) to {@code end} (exclusive) along one dimension.
     *
     * @param dim   the dimension
     * @param start the first index kept
     * @param end   one past the last index kept
     * @return the slice
     */
    public Variable slice(int dim, int start, int end) {
        Variable out = result(data.slice(dim, start, end), this);
        return out.onBackward(() ->
                this.accumulate(placeSlice(out.grad, data.shape(), dim, start)));
    }

    /**
     * Joins variables along one dimension. All other dimensions must match.
     *
     * @param dim   the dimension to join along
     * @param parts the variables, in order
     * @return the joined variable
     */
    public static Variable concat(int dim, Variable... parts) {
        Tensor[] tensors = new Tensor[parts.length];
        for (int i = 0; i < parts.length; i++) {
            tensors[i] = parts[i].data;
        }
        Variable out = result(Tensors.concat(dim, tensors), parts);
        return out.onBackward(() -> {
            int offset = 0;
            for (Variable part : parts) {
                int size = part.data.shape()[dim];
                part.accumulate(out.grad.slice(dim, offset, offset + size));
                offset += size;
            }
        });
    }

    /**
     * Returns zeros of {@code shape} with {@code piece} written in along {@code dim}, starting at
     * {@code start}.
     */
    private static Tensor placeSlice(Tensor piece, int[] shape, int dim, int start) {
        Tensor[] parts = new Tensor[3];
        int count = 0;
        if (start > 0) {
            int[] before = shape.clone();
            before[dim] = start;
            parts[count++] = FACTORY.zeros(before);
        }
        parts[count++] = piece;
        int after = shape[dim] - start - piece.shape()[dim];
        if (after > 0) {
            int[] rest = shape.clone();
            rest[dim] = after;
            parts[count++] = FACTORY.zeros(rest);
        }
        return Tensors.concat(dim, Arrays.copyOf(parts, count));
    }

    // ------------------------------------------------------- neural-net pieces

    /**
     * Looks up one row of {@code table} per token, as in an embedding layer.
     *
     * @param table  a {@code [vocab, dim]} matrix
     * @param tokens the token IDs
     * @return a {@code [tokens.length, dim]} matrix
     * @throws IndexOutOfBoundsException if a token ID is outside the table
     */
    public static Variable embedding(Variable table, int[] tokens) {
        int[] tableShape = table.data.shape();
        int vocab = tableShape[0];
        int dim = tableShape[1];
        float[] weights = table.data.toArray();
        float[] rows = new float[tokens.length * dim];
        for (int i = 0; i < tokens.length; i++) {
            if (tokens[i] < 0 || tokens[i] >= vocab) {
                throw new IndexOutOfBoundsException("Token " + tokens[i]
                        + " is outside a vocabulary of " + vocab + ".");
            }
            System.arraycopy(weights, tokens[i] * dim, rows, i * dim, dim);
        }
        int[] tokenIds = tokens.clone();
        Variable out = result(FACTORY.create(rows, new int[] {tokens.length, dim}), table);
        return out.onBackward(() -> {
            // Each row's gradient goes back to the table row it was copied from.
            // A token that appears several times collects all of its gradients.
            float[] g = out.grad.toArray();
            float[] tableGrad = new float[vocab * dim];
            for (int i = 0; i < tokenIds.length; i++) {
                int row = tokenIds[i] * dim;
                for (int j = 0; j < dim; j++) {
                    tableGrad[row + j] += g[i * dim + j];
                }
            }
            table.accumulate(FACTORY.create(tableGrad, tableShape));
        });
    }

    /**
     * The softmax along one axis, built from basic operations. The maximum is
     * subtracted first for numerical stability; it does not change the result.
     *
     * @param axis the axis whose values sum to 1 afterwards
     * @return the probabilities
     */
    public Variable softmax(int axis) {
        Variable shifted = sub(constant(data.max(axis)));
        Variable e = shifted.exp();
        return e.div(e.sum(axis));
    }

    /**
     * Layer normalization over the last axis, then a learned scale and shift.
     *
     * @param gamma the scale, shape {@code [dim]}
     * @param beta  the shift, shape {@code [dim]}
     * @param eps   added to the variance to avoid dividing by zero
     * @return the normalized variable
     */
    public Variable layerNorm(Variable gamma, Variable beta, float eps) {
        int last = data.rank() - 1;
        Variable centered = sub(mean(last));
        Variable variance = centered.pow(2f).mean(last);
        Variable normalized = centered.div(variance.add(eps).sqrt());
        return normalized.mul(gamma).add(beta);
    }

    /**
     * GELU activation (tanh approximation), matching {@code torch.Functional.gelu}.
     *
     * @return {@code gelu(this)}
     */
    public Variable gelu() {
        final float sqrt2OverPi = (float) Math.sqrt(2.0 / Math.PI);
        Variable inner = add(pow(3f).mul(0.044715f)).mul(sqrt2OverPi);
        return mul(inner.tanh().add(1f)).mul(0.5f);
    }

    /**
     * The average cross-entropy loss of predicting {@code targets} from {@code logits}.
     *
     * <p>Computed in one step instead of from basic operations, because its
     * gradient has a simple closed form: {@code (softmax(logits) - onehot(targets)) / n}.
     * Uses log-sum-exp with the row maximum subtracted, so large logits do not overflow.</p>
     *
     * @param logits  a {@code [n, vocab]} matrix of raw scores
     * @param targets the correct token ID for each of the {@code n} rows
     * @return a one-element variable holding the mean loss
     * @throws IllegalArgumentException if the shapes do not match
     */
    public static Variable crossEntropy(Variable logits, int[] targets) {
        int[] shape = logits.data.shape();
        if (shape.length != 2 || shape[0] != targets.length) {
            throw new IllegalArgumentException(
                    "crossEntropy needs [n, vocab] logits and n targets, got "
                    + Arrays.toString(shape) + " and " + targets.length + " targets.");
        }
        int n = shape[0];
        int vocab = shape[1];
        float[] z = logits.data.toArray();
        float[] probs = new float[z.length];
        double total = 0;
        for (int i = 0; i < n; i++) {
            if (targets[i] < 0 || targets[i] >= vocab) {
                throw new IllegalArgumentException("Target " + targets[i]
                        + " is outside a vocabulary of " + vocab + ".");
            }
            int row = i * vocab;
            float max = Float.NEGATIVE_INFINITY;
            for (int j = 0; j < vocab; j++) {
                max = Math.max(max, z[row + j]);
            }
            double sumExp = 0;
            for (int j = 0; j < vocab; j++) {
                double e = Math.exp(z[row + j] - max);
                probs[row + j] = (float) e;
                sumExp += e;
            }
            for (int j = 0; j < vocab; j++) {
                probs[row + j] /= (float) sumExp;
            }
            double logSumExp = max + Math.log(sumExp);
            total += logSumExp - z[row + targets[i]];
        }
        int[] targetIds = targets.clone();
        Variable out = result(
                FACTORY.create(new float[] {(float) (total / n)}, new int[] {1}), logits);
        return out.onBackward(() -> {
            float scale = out.grad.toArray()[0] / n;
            float[] g = probs.clone();
            for (int i = 0; i < n; i++) {
                g[i * vocab + targetIds[i]] -= 1f;
            }
            for (int k = 0; k < g.length; k++) {
                g[k] *= scale;
            }
            logits.accumulate(FACTORY.create(g, shape));
        });
    }

    @Override
    public String toString() {
        return "Variable(" + data + (requiresGrad ? ", requiresGrad" : "") + ")";
    }
}
