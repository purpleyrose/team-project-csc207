package interface_adapter.corpus_overview;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.Corpus;
import entities.CorpusSource;
import entities.SourceType;
import java.util.List;
import org.junit.jupiter.api.Test;

class CorpusOverviewPresenterTest {

    @Test
    void mixedSourcesKeepLocalRemovalIndicesSeparateFromGutenberg() {
        Corpus corpus = new Corpus(List.of(
                new CorpusSource("notes.txt", SourceType.LOCAL_FILE, "abc"),
                new CorpusSource("Hamlet", SourceType.GUTENBERG, "defgh"),
                new CorpusSource("essay.txt", SourceType.LOCAL_FILE, "ijk")), 10);

        var state = CorpusOverviewPresenter.snapshot(corpus);
        assertEquals(3, state.sources().size());
        assertEquals(0, state.sources().get(0).localIndex());
        assertEquals(-1, state.sources().get(1).localIndex());
        assertEquals(1, state.sources().get(2).localIndex());
        assertEquals("Project Gutenberg", state.sources().get(1).sourceType());
        assertEquals(corpus.getFullText().length(), state.textLength());
        assertEquals(corpus.isLargeEnoughToTrain(), state.readyForTraining());
    }

    @Test
    void nullCorpusHasEmptySnapshot() {
        var state = CorpusOverviewPresenter.snapshot(null);
        assertTrue(state.sources().isEmpty());
        assertEquals(0, state.textLength());
        assertFalse(state.readyForTraining());
    }

    @Test
    void previewIsTruncatedWithoutSplittingUnicodeCharacters() {
        String text = "😊".repeat(605);
        Corpus corpus = new Corpus(List.of(
                new CorpusSource("emoji.txt", SourceType.LOCAL_FILE, text)), 1);
        var state = CorpusOverviewPresenter.snapshot(corpus);
        assertTrue(state.sources().get(0).preview().endsWith("..."));
        assertEquals(600, state.sources().get(0).preview().replace("...", "")
                .codePointCount(0, state.sources().get(0).preview().length() - 3));
    }
}
