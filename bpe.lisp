;;; bpe.lisp — Byte-pair encoding (Pass 2)
;;; Learns subword merges for tokens not in the symbol-level vocabulary.

;;; ===== State =====

(defvar *bpe-merges* nil
  "Ordered list of (left . right) merge pairs.")

(defvar *bpe-vocab* (make-hash-table :test #'equal)
  "Hash table mapping subword string to integer ID.")

(defvar *unk-id* nil
  "Integer ID for the <UNK> token.")

;;; ===== Character splitting =====

(defun token-to-chars (token)
  "Split TOKEN into a list of single-character strings.
   Returns NIL for empty string."
  (when (plusp (length token))
    (loop for i below (length token)
          collect (string (char token i)))))

;;; ===== Merge primitives =====

(defun merge-pair (pair word)
  "Apply merge PAIR (left . right) to WORD (list of subword strings).
   Returns a new list with all adjacent occurrences of left,right replaced
   by their concatenation."
  (let ((a (car pair))
        (b (cdr pair))
        (result nil)
        (rest word))
    (loop while rest
          do (if (and (cdr rest)
                      (string= (car rest) a)
                      (string= (cadr rest) b))
                 (progn
                   (push (concatenate 'string a b) result)
                   (setf rest (cddr rest)))
                 (progn
                   (push (car rest) result)
                   (setf rest (cdr rest)))))
    (nreverse result)))

(defun count-pairs (word-freqs)
  "Count all adjacent pairs in WORD-FREQS (hash table: word-as-list -> freq).
   Returns hash table: (left . right) -> weighted count."
  (let ((pairs (make-hash-table :test #'equal)))
    (maphash
     (lambda (word freq)
       (loop for tail on word
             while (cdr tail)
             do (let ((key (cons (car tail) (cadr tail))))
                  (incf (gethash key pairs 0) freq))))
     word-freqs)
    pairs))

;;; ===== Training =====

(defun train-bpe (unknown-tokens num-merges)
  "Train BPE on UNKNOWN-TOKENS (list of strings, possibly with repeats).
   Learns up to NUM-MERGES merge rules.
   Returns an ordered list of (left . right) pairs."
  (let ((word-freqs (make-hash-table :test #'equal))
        (merges nil))
    ;; Build frequency table: char-list -> count
    (dolist (tok unknown-tokens)
      (let ((chars (token-to-chars tok)))
        (when chars
          (incf (gethash chars word-freqs 0)))))
    ;; Iteratively find and apply best merge
    (dotimes (i num-merges (nreverse merges))
      (let* ((pairs (count-pairs word-freqs))
             (best-pair nil)
             (best-count 0))
        ;; Find most frequent pair
        (maphash (lambda (pair count)
                   (when (> count best-count)
                     (setf best-pair pair
                           best-count count)))
                 pairs)
        ;; Stop if no pairs remain
        (unless best-pair (return (nreverse merges)))
        ;; Record and apply this merge
        (push best-pair merges)
        (let ((new-freqs (make-hash-table :test #'equal)))
          (maphash (lambda (word freq)
                     (let ((merged (merge-pair best-pair word)))
                       (incf (gethash merged new-freqs 0) freq)))
                   word-freqs)
          (setf word-freqs new-freqs))))))

;;; ===== Encoding =====

(defun apply-merges (chars merges)
  "Apply MERGES (list of pairs) to CHARS (list of single-char strings).
   Returns list of subword strings after all applicable merges."
  (let ((current chars))
    (dolist (merge merges current)
      (setf current (merge-pair merge current)))))

(defun bpe-encode-token (token)
  "Encode TOKEN using learned merges.
   Returns list of integer IDs.  Unknown subwords get *unk-id*."
  (let* ((chars (token-to-chars token))
         (subwords (if chars (apply-merges chars *bpe-merges*) nil)))
    (mapcar (lambda (sw) (or (gethash sw *bpe-vocab*) *unk-id*))
            subwords)))

;;; ===== Vocabulary building =====

(defun build-bpe-vocab (merges)
  "Build *bpe-vocab* from MERGES.  Assigns IDs starting from *next-id*.
   Registers all single characters found in merge rules, then each merged
   symbol, then the <UNK> fallback token."
  (setf *bpe-merges* merges)
  (setf *bpe-vocab* (make-hash-table :test #'equal))
  ;; Collect all unique characters from merge rules
  (let ((chars (make-hash-table :test #'equal)))
    (dolist (merge merges)
      (loop for ch across (car merge)
            do (setf (gethash (string ch) chars) t))
      (loop for ch across (cdr merge)
            do (setf (gethash (string ch) chars) t)))
    ;; Register single characters first
    (let ((sorted-chars nil))
      (maphash (lambda (ch val)
                 (declare (ignore val))
                 (push ch sorted-chars))
               chars)
      (setf sorted-chars (sort sorted-chars #'string<))
      (dolist (ch sorted-chars)
        (unless (gethash ch *bpe-vocab*)
          (setf (gethash ch *bpe-vocab*) *next-id*)
          (incf *next-id*)))))
  ;; Register merged symbols in merge order
  (dolist (merge merges)
    (let ((merged (concatenate 'string (car merge) (cdr merge))))
      (unless (gethash merged *bpe-vocab*)
        (setf (gethash merged *bpe-vocab*) *next-id*)
        (incf *next-id*))))
  ;; UNK fallback
  (setf *unk-id* *next-id*)
  (setf (gethash "<UNK>" *bpe-vocab*) *unk-id*)
  (incf *next-id*))

;;; ===== Persistence =====

(defun save-merges (merges filepath)
  "Write MERGES to FILEPATH as a readable S-expression.
   Format: list of (left right) sublists."
  (with-open-file (out filepath :direction :output :if-exists :supersede)
    (prin1 (mapcar (lambda (m) (list (car m) (cdr m))) merges) out)
    (terpri out)))

(defun load-merges (filepath)
  "Read merge rules from FILEPATH.  Returns list of (left . right) pairs."
  (with-open-file (in filepath :direction :input)
    (mapcar (lambda (pair) (cons (first pair) (second pair)))
            (read in))))
