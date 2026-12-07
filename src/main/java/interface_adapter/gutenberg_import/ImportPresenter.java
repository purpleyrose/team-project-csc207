package interface_adapter.gutenberg_import;

import use_case.gutenberg_import.ImportOutputBoundary;
import use_case.gutenberg_import.ImportOutputData;

import javax.swing.SwingUtilities;
import java.util.Objects;

/** Converts the import use case's output into observable Swing presentation state. */
public class ImportPresenter implements ImportOutputBoundary {
    private final ImportViewModel viewModel;

    public ImportPresenter(ImportViewModel viewModel) {
        this.viewModel = Objects.requireNonNull(viewModel, "viewModel");
    }

    @Override
    public void prepareSuccessView(ImportOutputData outputData) {
        Objects.requireNonNull(outputData, "outputData");
        ImportViewModel.ImportResult result = new ImportViewModel.ImportResult(
                outputData.getBookId(),
                outputData.getTitle(),
                outputData.getImportedTextLength(),
                outputData.getCorpusTextLength(),
                outputData.getSourceCount(),
                outputData.isReadyForTraining());
        onEventDispatchThread(() -> viewModel.showSuccess(result));
    }

    @Override
    public void prepareFailView(String error) {
        String message = error == null || error.isBlank()
                ? "Could not import the selected Gutenberg book."
                : error;
        onEventDispatchThread(() -> viewModel.showError(message));
    }

    private void onEventDispatchThread(Runnable update) {
        if (SwingUtilities.isEventDispatchThread()) {
            update.run();
        } else {
            SwingUtilities.invokeLater(update);
        }
    }
}
