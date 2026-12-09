package torch.autograd;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;

import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.Test;
import torch.FastTensor;
import torch.Tensor;

/** Tests for {@link Parameter}'s per-thread leaves, used to train windows in parallel. */
class ParameterWorkerLeafTest {

    /**
     * Creates a tensor of the given values.
     *
     * @param values the values
     * @return the tensor, shape {@code [values.length]}
     */
    private static Tensor tensor(float... values) {
        return new FastTensor(values, new int[] {values.length});
    }

    /**
     * A bound thread gets its own leaf with the same value; unbinding brings back the shared
     * leaf.
     */
    @Test
    void bindingGivesThisThreadPrivateLeaf() {
        Parameter parameter = new Parameter(tensor(1, 2));
        Variable shared = parameter.get();

        Variable leaf = parameter.bindWorkerLeaf();

        assertSame(leaf, parameter.get());
        assertNotSame(shared, leaf);
        assertSame(shared.data(), leaf.data());
        parameter.unbindWorkerLeaf();
        assertSame(shared, parameter.get());
    }

    /** A leaf bound on one thread is invisible to other threads. */
    @Test
    void otherThreadsStillSeeTheSharedLeaf() throws Exception {
        Parameter parameter = new Parameter(tensor(1, 2));
        Variable shared = parameter.get();
        parameter.bindWorkerLeaf();
        try {
            Variable seenElsewhere = CompletableFuture.supplyAsync(parameter::get).get();

            assertSame(shared, seenElsewhere);
        } finally {
            parameter.unbindWorkerLeaf();
        }
    }

    /** A backward pass through a private leaf leaves the shared gradient untouched. */
    @Test
    void backwardThroughPrivateLeafDoesNotTouchTheSharedGradient() {
        Parameter parameter = new Parameter(tensor(1, 2));
        Variable leaf = parameter.bindWorkerLeaf();
        try {
            parameter.get().mul(3f).sumAll().backward();
        } finally {
            parameter.unbindWorkerLeaf();
        }

        assertArrayEquals(new float[] {3, 3}, leaf.grad().toArray(), 0f);
        assertNull(parameter.grad());
    }

    /** Added gradients sum into the shared gradient. */
    @Test
    void addGradAccumulates() {
        Parameter parameter = new Parameter(tensor(1, 2));

        parameter.addGrad(tensor(1, 1));
        parameter.addGrad(tensor(0.5f, 2));

        assertArrayEquals(new float[] {1.5f, 3}, parameter.grad().toArray(), 0f);
    }
}
