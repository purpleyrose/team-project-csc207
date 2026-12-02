package interface_adapter.load_corpus;

import use_case.load_corpus.LoadCorpusInputBoundary;
import use_case.load_corpus.LoadCorpusInputData;

import java.nio.file.Path;
import java.util.List;

/**
 * Sends the selected files paths to the Load Corpus use case.
 */
public class LoadCorpusController {
    private final LoadCorpusInputBoundary interactor;

    public LoadCorpusController(LoadCorpusInputBoundary interactor) {
        this.interactor = interactor;
    }

    /**
     * Starts a load request with the selected file paths
     * @param paths the paths of the selected files
     */
    public void execute(List<Path> paths){
        LoadCorpusInputData inoutData = new LoadCorpusInputData(paths);
        interactor.execute(inoutData);
    }
}
