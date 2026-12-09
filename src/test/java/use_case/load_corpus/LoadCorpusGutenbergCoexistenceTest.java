package use_case.load_corpus;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import data_access.InMemoryCorpusStore;
import entities.Corpus;
import entities.CorpusSource;
import entities.SourceType;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

/** Regression test for #52: local operations must never discard imported Gutenberg books. */
class LoadCorpusGutenbergCoexistenceTest {

    @Test
    void localLoadAndRemovalKeepGutenbergSourceInSharedStore() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        CorpusSource gutenberg = new CorpusSource(
                "Hamlet", SourceType.GUTENBERG, "Gutenberg book text");
        store.setActiveCorpus(new Corpus(List.of(gutenberg), 10));
        TrackingPresenter presenter = new TrackingPresenter();
        LoadCorpusInteractor interactor = new LoadCorpusInteractor(
                path -> "Local file training text", store, presenter, 10);

        interactor.execute(new LoadCorpusInputData(List.of(Path.of("notes.txt"))));
        assertNull(presenter.failure);
        assertEquals(2, store.getCorpus().getSources().size());
        assertEquals("Hamlet", store.getCorpus().getSources().get(0).getTitle());
        assertEquals("notes.txt", store.getCorpus().getSources().get(1).getTitle());

        interactor.execute(new LoadCorpusInputData(0));
        assertEquals(1, store.getCorpus().getSources().size());
        assertEquals("Hamlet", store.getCorpus().getSources().get(0).getTitle());
        assertEquals("Gutenberg book text", store.getCorpus().getSources().get(0).getText());
    }

    private static final class TrackingPresenter implements LoadCorpusOutputBoundary {
        private String failure;

        @Override
        public void prepareSuccessView(LoadCorpusOutputData output) {
            failure = null;
        }

        @Override
        public void prepareFailView(String error) {
            failure = error;
        }
    }
}
