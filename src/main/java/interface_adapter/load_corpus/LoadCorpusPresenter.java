package interface_adapter.load_corpus;

import use_case.load_corpus.LoadCorpusOutputBoundary;
import use_case.load_corpus.LoadCorpusOutputData;

public class LoadCorpusPresenter implements LoadCorpusOutputBoundary{
    private final LoadCorpusViewModel viewModel;

    public LoadCorpusPresenter(LoadCorpusViewModel viewModel){
        this.viewModel = viewModel;
    }

    @Override
    public void prepareSuccessView(LoadCorpusOutputData outputData){
        viewModel.setMessage("Loaded " + outputData.getFileCount() + " files, " + outputData.getTextLength() + " characters.");
    }

    @Override
    public void prepareFailView(String error){
        viewModel.setMessage(error);
    }
}
