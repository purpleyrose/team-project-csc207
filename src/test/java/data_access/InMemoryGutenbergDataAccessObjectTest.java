package data_access;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.DownloadDataAccessInterface;
import use_case.gutenberg_import.GutenbergTextCleaner;
import use_case.gutenberg_search.SearchDataAccessInterface;

class InMemoryGutenbergDataAccessObjectTest {
    private final InMemoryGutenbergDataAccessObject dao =
            new InMemoryGutenbergDataAccessObject();

    @Test
    void searchesAuthorAndTitle() {
        SearchDataAccessInterface search = dao;
        assertEquals(3, search.searchBooks("Shakespeare", null, null, false).size());
        assertEquals("Paradise Lost",
                search.searchBooks("Paradise Lost", null, null, false).get(0).getTitle());
    }

    @Test
    void filtersBySubjectAndYears() {
        assertEquals(3, dao.searchBooks("tragedy", 1500, 1750, true).size());
        assertTrue(dao.searchBooks("Jane Austen", 1500, 1750, false).isEmpty());
        assertEquals(1, dao.searchBooks("austen", null, null, false).size());
    }

    @Test
    void downloadsActualBundledSampleText() {
        DownloadDataAccessInterface download = dao;
        GutenbergBook book = dao.searchBooks("Hamlet", null, null, false).get(0);
        String raw = download.downloadPlainText(book);
        assertTrue(raw.contains("START OF THE PROJECT GUTENBERG EBOOK"));
        String clean = GutenbergTextCleaner.clean(raw);
        assertTrue(clean.contains("At the old stone gate"));
        assertFalse(clean.contains("START OF THE PROJECT GUTENBERG EBOOK"));
        assertFalse(clean.contains("END OF THE PROJECT GUTENBERG EBOOK"));
    }

    @Test
    void rejectsUnavailableText() {
        GutenbergBook macbeth = dao.searchBooks("Macbeth", null, null, false).get(0);
        assertThrows(IllegalStateException.class, () -> dao.downloadPlainText(macbeth));
    }

    @Test
    void rejectsUnknownBookAndInvalidYears() {
        GutenbergBook missing = new GutenbergBook(999999, "Unknown", List.of(), Map.of());
        assertThrows(IllegalArgumentException.class, () -> dao.downloadPlainText(missing));
        assertThrows(IllegalArgumentException.class,
                () -> dao.searchBooks("", 1800, 1700, false));
    }

    @Test
    void returnsNoMatchesWithoutNetworkAccess() {
        assertTrue(dao.searchBooks("nothing like this", null, null, false).isEmpty());
    }
}
