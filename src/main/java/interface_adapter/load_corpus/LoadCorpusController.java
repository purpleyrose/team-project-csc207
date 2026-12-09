package interface_adapter.load_corpus;

import java.nio.file.Path;
import java.util.List;
import use_case.load_corpus.LoadCorpusInputBoundary;
import use_case.load_corpus.LoadCorpusInputData;

/**
 * Sends the selected files paths to the Load Corpus use case.
 */
public class LoadCorpusController {
    private final LoadCorpusInputBoundary interactor;

    /**
     * Creates a controller for the Load Corpus use case.
     *
     * @param interactor the input boundary that receives load requests
     */
    public LoadCorpusController(LoadCorpusInputBoundary interactor) {
        this.interactor = interactor;
    }

    /**
     * Starts a load request with the selected file paths.
     *
     * @param paths the paths of the selected files
     */
    public void execute(List<Path> paths) {
        LoadCorpusInputData inputData = new LoadCorpusInputData(paths);
        interactor.execute(inputData);
    }

    /**
     * Asks the use case to remove the selected source from the active corpus.
     *
     * @param sourceIndex the selected position in the active source list
     */
    public void removeSource(int sourceIndex) {
        interactor.execute(new LoadCorpusInputData(sourceIndex));
    }
}
