package trainer;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** Tests for {@link BatchSampler} and {@link Batch}. */
class BatchSamplerTest {

    private static int[] range(int n) {
        int[] data = new int[n];
        for (int i = 0; i < n; i++) {
            data[i] = i;
        }
        return data;
    }

    @Test
    void batchHasBatchSizeTimesContextLengthTokens() {
        Batch batch = new BatchSampler(range(100), 4, 8, 1).next();
        assertEquals(32, batch.inputs().length);
        assertEquals(32, batch.targets().length);
    }

    @Test
    void eachWindowIsConsecutiveAndTargetsAreShiftedByOne() {
        // With data 0..99, every window is a run of consecutive numbers.
        Batch batch = new BatchSampler(range(100), 5, 6, 7).next();
        int[] in = batch.inputs();
        int[] out = batch.targets();
        for (int w = 0; w < 5; w++) {
            for (int j = 0; j < 6; j++) {
                int k = w * 6 + j;
                assertEquals(in[k] + 1, out[k], "target follows input");
                if (j > 0) {
                    assertEquals(in[k - 1] + 1, in[k], "window is consecutive");
                }
            }
        }
    }

    @Test
    void windowsNeverRunPastTheEnd() {
        BatchSampler sampler = new BatchSampler(range(10), 50, 9, 3);
        for (int i = 0; i < 20; i++) {
            for (int t : sampler.next().targets()) {
                assertTrue(t < 10);
            }
        }
    }

    @Test
    void sameSeedGivesSameBatchesAndDifferentSeedsDiffer() {
        BatchSampler a = new BatchSampler(range(1000), 4, 8, 42);
        BatchSampler b = new BatchSampler(range(1000), 4, 8, 42);
        BatchSampler c = new BatchSampler(range(1000), 4, 8, 43);
        int[] first = a.next().inputs();
        assertArrayEquals(first, b.next().inputs());
        assertFalse(java.util.Arrays.equals(first, c.next().inputs()));
    }

    @Test
    void textOfExactlyOneWindowPlusOneTokenWorks() {
        Batch batch = new BatchSampler(range(5), 2, 4, 0).next();
        assertArrayEquals(new int[] {0, 1, 2, 3, 0, 1, 2, 3}, batch.inputs());
        assertArrayEquals(new int[] {1, 2, 3, 4, 1, 2, 3, 4}, batch.targets());
    }

    @Test
    void rejectsBadArgumentsWithUsefulMessages() {
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(null, 1, 1, 0));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(range(10), 0, 1, 0));
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(range(10), 1, 0, 0));
        IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
                () -> new BatchSampler(range(50), 1, 256, 0));
        assertTrue(e.getMessage().contains("50 tokens") && e.getMessage().contains("257"),
                e.getMessage());
    }

    @Test
    void samplerCopiesItsData() {
        int[] data = range(20);
        BatchSampler sampler = new BatchSampler(data, 1, 19, 0);
        java.util.Arrays.fill(data, 99);
        assertEquals(0, sampler.next().inputs()[0]);
    }

    @Test
    void batchCopiesArraysInAndOut() {
        int[] in = {1, 2};
        Batch batch = new Batch(in, new int[] {2, 3});
        in[0] = 99;
        batch.inputs()[1] = 99;
        assertArrayEquals(new int[] {1, 2}, batch.inputs());
    }

    @Test
    void batchRejectsMismatchedLengths() {
        assertThrows(IllegalArgumentException.class, () -> new Batch(new int[2], new int[3]));
    }
}
