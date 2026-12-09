package use_case.gutenberg_import;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import data_access.InMemoryCorpusStore;
import entities.Corpus;
import entities.CorpusSource;
import entities.GutenbergBook;
import entities.SourceType;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class ImportInteractorTest {
    private static final GutenbergBook HAMLET = new GutenbergBook(900001, "Hamlet",
            List.of("William Shakespeare"), Map.of("text/plain; charset=utf-8", "fake://hamlet"));

    private static final String RAW_HAMLET =
            "Project Gutenberg licence header\n"
                    + "*** START OF THE PROJECT GUTENBERG EBOOK HAMLET ***\n"
                    + "To be, or not to be.\n"
                    + "*** END OF THE PROJECT GUTENBERG EBOOK HAMLET ***\n"
                    + "Project Gutenberg licence footer\n";

    @Test
    void importsBookAndPreservesLocalSourcesMetadataAndThreshold() {
        InMemoryCorpusStore sharedStore = new InMemoryCorpusStore();
        CorpusSource local = new CorpusSource("notes.txt", SourceType.LOCAL_FILE, "My local text");
        Corpus previous = new Corpus(List.of(local), 100);
        sharedStore.setActiveCorpus(previous);
        CapturingPresenter presenter = new CapturingPresenter();

        new ImportInteractor(book -> RAW_HAMLET, sharedStore, presenter)
                .execute(new ImportInputData(HAMLET));

        assertNull(presenter.failure);
        assertNotNull(presenter.success);
        assertNotSame(previous, sharedStore.getCorpus());
        assertEquals(1, previous.getSources().size());
        assertEquals(2, sharedStore.getCorpus().getSources().size());
        assertSame(local, sharedStore.getCorpus().getSources().get(0));
        CorpusSource imported = sharedStore.getCorpus().getSources().get(1);
        assertEquals("Hamlet", imported.getTitle());
        assertEquals(SourceType.GUTENBERG, imported.getSourceType());
        assertEquals(Integer.valueOf(900001), imported.getGutenbergId());
        assertEquals(List.of("William Shakespeare"), imported.getAuthors());
        assertEquals("To be, or not to be.", imported.getText());
        assertEquals("My local text\nTo be, or not to be.", sharedStore.getCorpus().getFullText());
        assertEquals(sharedStore.getCorpus().size(), presenter.success.getCorpusTextLength());
        assertEquals(2, presenter.success.getSourceCount());
        assertFalse(sharedStore.getCorpus().isLargeEnoughToTrain());
        assertFalse(presenter.success.isReadyForTraining());
        assertEquals(900001, presenter.success.getBookId());
    }

    @Test
    void importsIntoEmptySharedStore() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        CapturingPresenter presenter = new CapturingPresenter();
        new ImportInteractor(book -> RAW_HAMLET, store, presenter)
                .execute(new ImportInputData(HAMLET));
        assertNotNull(presenter.success);
        assertEquals(1, store.getCorpus().getSources().size());
        assertEquals(20, presenter.success.getImportedTextLength());
        assertTrue(presenter.success.isReadyForTraining());
    }

    @Test
    void downloadFailurePreservesActiveCorpus() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        Corpus initial = new Corpus(List.of(
                new CorpusSource("original", SourceType.LOCAL_FILE, "Existing content")), 8);
        store.setActiveCorpus(initial);
        CapturingPresenter presenter = new CapturingPresenter();
        new ImportInteractor(book -> {
            throw new IllegalStateException("No plain text available");
        }, store, presenter).execute(new ImportInputData(HAMLET));
        assertNull(presenter.success);
        assertTrue(presenter.failure.contains("No plain text available"));
        assertSame(initial, store.getCorpus());
    }

    @Test
    void blankDownloadPreservesActiveCorpus() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        final Corpus initial = store.getCorpus();
        CapturingPresenter presenter = new CapturingPresenter();
        new ImportInteractor(book -> "  \n  ", store, presenter)
                .execute(new ImportInputData(HAMLET));
        assertNotNull(presenter.failure);
        assertTrue(presenter.failure.contains("no usable text"));
        assertSame(initial, store.getCorpus());
    }

    @Test
    void nullDownloadPreservesActiveCorpus() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        Corpus initial = store.getCorpus();
        CapturingPresenter presenter = new CapturingPresenter();
        new ImportInteractor(book -> null, store, presenter)
                .execute(new ImportInputData(HAMLET));
        assertNotNull(presenter.failure);
        assertSame(initial, store.getCorpus());
    }

    @Test
    void invalidSelectionDoesNotDownloadOrChangeCorpus() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        Corpus initial = store.getCorpus();
        CapturingPresenter presenter = new CapturingPresenter();
        new ImportInteractor(book -> fail("Should not download"), store, presenter)
                .execute(new ImportInputData(null));
        assertNotNull(presenter.failure);
        assertSame(initial, store.getCorpus());
    }

    @Test
    void repeatedImportsDoNotDuplicateSources() {
        InMemoryCorpusStore store = new InMemoryCorpusStore();
        CapturingPresenter presenter = new CapturingPresenter();
        int[] downloadCount = {0};

        ImportInteractor interactor = new ImportInteractor(book -> {
            downloadCount[0]++;
            return RAW_HAMLET;
        }, store, presenter);

        interactor.execute(new ImportInputData(HAMLET));
        assertNotNull(presenter.success);
        assertEquals(1, store.getCorpus().getSources().size());
        assertEquals(1, downloadCount[0]);
        final Corpus afterFirstImport = store.getCorpus();

        interactor.execute(new ImportInputData(HAMLET));
        assertNotNull(presenter.failure);
        assertTrue(presenter.failure.contains("already in the corpus"));
        assertSame(afterFirstImport, store.getCorpus());
        assertEquals(1, store.getCorpus().getSources().size());
        assertEquals(1, downloadCount[0]);
    }

    @Test
    void existingLocalSourceHasNoGutenbergMetadata() {
        CorpusSource local = new CorpusSource("notes.txt", SourceType.LOCAL_FILE, "hello");
        assertNull(local.getGutenbergId());
        assertEquals(List.of(), local.getAuthors());
    }

    private static final class CapturingPresenter implements ImportOutputBoundary {
        private ImportOutputData success;
        private String failure;

        @Override
        public void prepareSuccessView(ImportOutputData data) {
            success = data;
            failure = null;
        }

        @Override
        public void prepareFailView(String error) {
            failure = error;
        }
    }
}
