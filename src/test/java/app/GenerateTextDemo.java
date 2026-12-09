package app;

import java.util.List;
import java.util.Optional;
import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import torch.NaiveTensor;
import torch.Tensor;
import use_case.generate_text.ModelGeneration;

/**
 * Starts Text Generation Studio with phrases from Hamlet's soliloquy (Act 3, Scene 1), one per
 * token.
 * Try the same prompt at temperatures 0.2 and 2.0 to compare how often each phrase appears.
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
            ModelGeneration model = new DemoPhraseModel();
            JFrame app = new AppBuilder()
                    .addTrainingView()
                    .addTrainModelUseCase()
                    .addGenerateTextView()
                    .addGenerateTextUseCase(() -> Optional.of(model))
                    .addExportTextUseCase()
                    .build();
            app.setVisible(true);
        });
    }

    /** Supplies the same phrase scores for every prompt. The app's sampler chooses each token. */
    private static final class DemoPhraseModel implements ModelGeneration {
        private static final List<String> PHRASES = List.of(
                " To be or not to be,", " that is the question.",
                " To die, to sleep,", " perchance to dream.",
                " Ay, there’s the rub.", " What dreams may come.");
        private final Tensor scores = new NaiveTensor(
                new float[] {1.5f, 1.2f, 0.9f, 0.6f, 0.3f, 0f}, new int[] {PHRASES.size()});

        @Override
        public int getContextLength() {
            return 1;
        }

        @Override
        public int[] encode(String prompt) {
            return new int[] {0};
        }

        @Override
        public Tensor nextTokenScore(int[] context) {
            return scores;
        }

        @Override
        public String decode(int token) {
            return PHRASES.get(token);
        }
    }
}
