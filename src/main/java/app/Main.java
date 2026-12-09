package app;

import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import data_access.GutendexSearchDataAccessObject;
import data_access.GutendexDownloadDataAccessObject;

/** Starts Text Generation Studio. */
public final class Main {

    /** Not instantiable. */
    private Main() {
    }

    /**
     * Builds the app and shows its window on the Swing thread.
     *
     * @param args unused
     */
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            JFrame app = new AppBuilder()
                    .addTrainingView()
                    .addTrainModelUseCase()
                    .addGenerateTextView()
                    .addGenerateTextUseCase()
                    .addLoadCorpus()
                    .addGutenbergImport(
                            new GutendexSearchDataAccessObject(),
                            new GutendexDownloadDataAccessObject()
                    )
                    .addExportTextUseCase()
                    .addSaveLoadModelUseCase()
                    .build();
            app.setVisible(true);
        });
    }
}