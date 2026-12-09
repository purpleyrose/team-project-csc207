package torch.optim;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;
import torch.FastTensorFactory;
import torch.TensorFactory;
import torch.autograd.Parameter;
import torch.autograd.Variable;

/** Tests for {@link AdamW} and {@link Parameter}. */
class AdamwTest {

    private static final TensorFactory F = new FastTensorFactory();

    private static Parameter scalar(float v) {
        return new Parameter(F.create(new float[] {v}, new int[] {1}));
    }

    @Test
    void firstStepMovesEachWeightByAboutTheLearningRate() {
        // Adam's first step is lr * sign(gradient), whatever the gradient's size.
        Parameter small = scalar(1f);
        Parameter big = scalar(1f);
        small.get().mul(0.001f).backward();
        big.get().mul(1000f).backward();
        new AdamW(List.of(small, big), 0.1f, 0f).step();
        assertEquals(0.9f, small.value().toArray()[0], 1e-4f);
        assertEquals(0.9f, big.value().toArray()[0], 1e-4f);
    }

    @Test
    void minimisesQuadratic() {
        // (w - 3)^2 has its minimum at w = 3.
        Parameter w = scalar(0f);
        Optimizer opt = new AdamW(List.of(w), 0.1f, 0f);
        Variable three = Variable.constant(F.create(new float[] {3f}, new int[] {1}));
        for (int i = 0; i < 500; i++) {
            opt.zeroGrad();
            w.get().sub(three).pow(2f).backward();
            opt.step();
        }
        assertEquals(3f, w.value().toArray()[0], 0.05f);
    }

    @Test
    void weightDecayShrinksWeightsWithZeroGradient() {
        Parameter w = scalar(2f);
        w.get().mul(0f).backward();
        new AdamW(List.of(w), 0.1f, 0.5f).step();
        // decay: 2 - 0.1 * 0.5 * 2 = 1.9; Adam's own step is 0 for a zero gradient
        assertEquals(1.9f, w.value().toArray()[0], 1e-5f);
    }

    @Test
    void parametersWithoutGradientsAreLeftAlone() {
        Parameter w = scalar(5f);
        new AdamW(List.of(w), 0.1f, 0.5f).step();
        assertEquals(5f, w.value().toArray()[0]);
    }

    @Test
    void zeroGradClearsGradients() {
        Parameter w = scalar(1f);
        w.get().mul(2f).backward();
        assertNotNull(w.grad());
        new AdamW(List.of(w), 0.1f, 0f).zeroGrad();
        assertNull(w.grad());
    }

    @Test
    void rejectsBadSettings() {
        List<Parameter> ps = List.of(scalar(1f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(List.of(), 0.1f, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(ps, 0f, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(ps, Float.NaN, 0f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(ps, 0.1f, -1f));
        assertThrows(IllegalArgumentException.class,
                () -> new AdamW(ps, 0.1f, 0f, 1f, 0.9f, 1e-8f));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(ps, 0.1f, 0f, 0.9f, 0.9f, 0f));
    }

    @Test
    void parameterSetReplacesValueAndClearsGradient() {
        Parameter w = scalar(1f);
        w.get().mul(2f).backward();
        w.set(F.create(new float[] {7f}, new int[] {1}));
        assertEquals(7f, w.value().toArray()[0]);
        assertNull(w.grad());
        assertThrows(IllegalArgumentException.class, () -> w.set(null));
    }
}
