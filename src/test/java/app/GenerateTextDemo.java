package app;

import torch.NaiveTensor;
import torch.Tensor;
import use_case.generate_text.ModelGeneration;

import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import java.util.Optional;

/**
 * Starts Text Generation Studio with a model that emits {@code " Test!"} for every token.
 * A slow write speed makes it easy to check that Stop keeps the visible text
 * when the model has already produced the rest of the continuation.
 */
public final class GenerateTextDemo {

    /** Not instantiable. */
    private GenerateTextDemo() {
    }

    /**
     * Builds the demo and shows its window on the Swing thread.
     *
     * @param args unused
     */
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            ModelGeneration model = new OneTokenModel();
            JFrame app = new AppBuilder()
                    .addTrainingView()
                    .addTrainModelUseCase()
                    .addGenerateTextView()
                    .addGenerateTextUseCase(() -> Optional.of(model))
                    .build();
            app.setVisible(true);
        });
    }

    /** A vocabulary with one token makes the displayed continuation repeatable. */
    private static final class OneTokenModel implements ModelGeneration {
        private final Tensor scores = new NaiveTensor(new float[]{0f}, new int[]{1});

        @Override
        public int getContextLength() {
            return 1;
        }

        @Override
        public int[] encode(String prompt) {
            return new int[]{0};
        }

        @Override
        public Tensor nextTokenScore(int[] context) {
            return scores;
        }

        @Override
        public String decode(int token) {
            return " Test!";
        }
    }
}
