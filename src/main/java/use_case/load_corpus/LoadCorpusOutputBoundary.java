package use_case.load_corpus;

public interface LoadCorpusOutputBoundary {
    void prepareSuccessView(LoadCorpusOutputData outputData);

    void prepareFailView(String error);
}
