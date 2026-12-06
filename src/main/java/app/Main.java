package app;

import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import java.util.Optional;

/** Starts Text Generation Studio. */
public final class Main {

    /** Not instantiable. */
    private Main() {
    }

    /**
     * Builds the app and shows its window on the Swing thread. This launcher supplies
     * an empty model source, so a valid Generate Text request reports a missing model.
     *
     * @param args unused
     */
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            JFrame app = new AppBuilder()
                    .addTrainingView()
                    .addTrainModelUseCase()
                    .addGenerateTextView()
                    .addGenerateTextUseCase(Optional::empty)
                    .addLoadCorpus()
                    .addExportTextUseCase()
                    .build();
            app.setVisible(true);
        });
    }
}
