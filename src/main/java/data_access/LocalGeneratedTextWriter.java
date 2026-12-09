package data_access;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import use_case.export_text.ExportDestination;
import use_case.export_text.GeneratedTextWriter;

/**
 * Saves the displayed text in UTF-8. A new export opens its destination with
 * {@link StandardOpenOption#CREATE_NEW}, so two saves cannot both claim the same name.
 * An approved replacement writes a temporary file beside the target before moving it into place.
 */
public final class LocalGeneratedTextWriter implements GeneratedTextWriter {
    /** Creates a writer for local text files. */
    public LocalGeneratedTextWriter() {
    }

    /**
     * {@inheritDoc}
     *
     * <p>An approved replacement follows a symbolic link to its target. An existing
     * target must be a writable regular file and its file system must support atomic moves.</p>
     */
    @Override
    public void write(ExportDestination destination, String displayedText) throws IOException {
        Path target = destination.path().toAbsolutePath();
        if (target.getParent() == null) {
            throw new IOException("Choose a file for the export.");
        }
        if (!destination.overwriteApproved()) {
            writeNewFile(target, displayedText);
            return;
        }

        if (Files.exists(target, LinkOption.NOFOLLOW_LINKS)) {
            target = target.toRealPath();
            if (!Files.isRegularFile(target) || !Files.isWritable(target)) {
                throw new IOException("Choose a writable file for the export: " + target);
            }
        }

        Path temp = Files.createTempFile(target.getParent(), ".generated-text-", ".tmp");
        try {
            Files.writeString(temp, displayedText, StandardCharsets.UTF_8);
            Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException failure) {
            discardPartialFile(temp, failure);
            throw failure;
        }
    }

    /**
     * Claims a new name before writing. Opening the writer outside the cleanup block
     * ensures a name conflict leaves the existing file alone.
     *
     * @param target the new file to create
     * @param text the displayed continuation
     * @throws IOException if the name is taken or writing or closing the file fails
     */
    private static void writeNewFile(Path target, String text) throws IOException {
        BufferedWriter writer = Files.newBufferedWriter(target, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        try (writer) {
            writer.write(text);
        } catch (IOException | RuntimeException failure) {
            discardPartialFile(target, failure);
            throw failure;
        }
    }

    /**
     * Removes a file created by the failed export and keeps the original error for the presenter.
     *
     * @param file the incomplete new file or the temporary replacement
     * @param failure the error that caused the export to stop
     */
    private static void discardPartialFile(Path file, Exception failure) {
        try {
            Files.deleteIfExists(file);
        } catch (IOException | RuntimeException cleanup) {
            failure.addSuppressed(cleanup);
        }
    }
}
