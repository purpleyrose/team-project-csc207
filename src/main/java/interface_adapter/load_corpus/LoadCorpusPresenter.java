package interface_adapter.load_corpus;

import use_case.load_corpus.LoadCorpusOutputBoundary;
import use_case.load_corpus.LoadCorpusOutputData;

/**
 * Turns Load Corpus results into status messages for the view.
 */
public class LoadCorpusPresenter implements LoadCorpusOutputBoundary {
    private final LoadCorpusViewModel viewModel;

    /**
     * Creates a presenter that sends status messages to the view model.
     *
     * @param viewModel the view model that holds the status message
     */
    public LoadCorpusPresenter(LoadCorpusViewModel viewModel) {
        this.viewModel = viewModel;
    }

    /**
     * Display how many files and character were loaded.
     *
     * @param outputData the file count and text length from a successful load
     */
    @Override
    public void prepareSuccessView(LoadCorpusOutputData outputData) {
        int fileCount = outputData.getFileCount();
        String fileWord = fileCount == 1 ? "file" : "files";

        viewModel.setCorpus(outputData);
        viewModel.setMessage("Active corpus: " + fileCount + " " + fileWord + ", "
                + outputData.getTextLength() + " characters.");
    }

    /**
     * Displays error message from a failed load.
     *
     * @param error the error message to display
     */
    @Override
    public void prepareFailView(String error) {
        viewModel.setMessage(error);
    }
}
