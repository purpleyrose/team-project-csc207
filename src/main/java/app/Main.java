package app;


import data_access.GutendexDownloadDataAccessObject;
import data_access.GutendexSearchDataAccessObject;
import javax.swing.JFrame;
import javax.swing.SwingUtilities;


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