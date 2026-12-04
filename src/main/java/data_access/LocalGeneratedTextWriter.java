package data_access;

import use_case.export_text.ExportDestination;
import use_case.export_text.GeneratedTextWriter;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.LinkOption;
import java.nio.file.StandardCopyOption;

/**
 * Exports generated text as a local UTF-8 file. The writer finishes a temporary file
 * in the destination directory before publishing it, so a failure while writing the
 * text leaves the destination untouched.
 *
 * <p>A new export uses a hard link so that a file created after the user chose the
 * name is preserved. An approved replacement uses an atomic move. The destination
 * file system must support the corresponding operation.</p>
 */
public final class LocalGeneratedTextWriter implements GeneratedTextWriter {
    /** Writes the text of an export into its temporary file. */
    @FunctionalInterface
    interface ContentWriter {
        /**
         * Fills the temporary file before it is published at the selected path.
         *
         * @param stagingFile the temporary file in the destination directory
         * @param text the displayed text to write
         * @throws IOException if writing the temporary file fails
         */
        void write(Path stagingFile, String text) throws IOException;
    }

    /** Writes the snapshot before the destination is created or replaced. */
    private final ContentWriter writeContents;

    /** Creates a writer that encodes the displayed text in UTF-8. */
    public LocalGeneratedTextWriter() {
        this((path, text) -> Files.writeString(path, text, StandardCharsets.UTF_8));
    }

    /**
     * Creates a writer with a supplied implementation for writing the temporary file.
     *
     * @param writeContents the operation used to fill the temporary file
     */
    LocalGeneratedTextWriter(ContentWriter writeContents) {
        this.writeContents = writeContents;
    }

    /**
     * {@inheritDoc}
     *
     * <p>When replacement is approved for a symbolic link, the writer follows the
     * link and replaces its target. An existing target must be a writable regular file.</p>
     */
    @Override
    public void write(ExportDestination destination, String displayedText) throws IOException {
        Path target = destination.path().toAbsolutePath();
        if (target.getParent() == null) {
            throw new IOException("Choose a file for the export.");
        }
        if (destination.overwriteApproved() && Files.exists(target, LinkOption.NOFOLLOW_LINKS)) {
            target = target.toRealPath();
            if (!Files.isRegularFile(target) || !Files.isWritable(target)) {
                throw new IOException("Choose a writable file for the export: " + target);
            }
        }

        Path temp = Files.createTempFile(target.getParent(), ".generated-text-", ".tmp");
        boolean moved = false;
        try {
            writeContents.write(temp, displayedText);
            if (destination.overwriteApproved()) {
                Files.move(temp, target, StandardCopyOption.ATOMIC_MOVE);
                moved = true;
            } else {
                try {
                    Files.createLink(target, temp);
                } catch (UnsupportedOperationException unsupported) {
                    throw new IOException("This folder cannot publish a new export safely. Choose another folder.",
                            unsupported);
                }
            }
        } finally {
            if (!moved) {
                Files.deleteIfExists(temp);
            }
        }
    }
}
