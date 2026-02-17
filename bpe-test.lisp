;;; bpe-test.lisp — Tests for the BPE module
;;; Usage: sbcl --script bpe-test.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))
(load (merge-pathnames "test-harness.lisp" *load-truename*))

;;; ===== BPE tests =====

;; token-to-chars
(test-equal "bpe: token-to-chars normal"
  '("H" "E" "L" "L" "O")
  (token-to-chars "HELLO"))

(test-equal "bpe: token-to-chars single char"
  '("X")
  (token-to-chars "X"))

(test-equal "bpe: token-to-chars empty"
  nil
  (token-to-chars ""))

;; merge-pair
(test-equal "bpe: merge-pair basic"
  '("AB" "C")
  (merge-pair (cons "A" "B") '("A" "B" "C")))

(test-equal "bpe: merge-pair no match"
  '("A" "C")
  (merge-pair (cons "X" "Y") '("A" "C")))

(test-equal "bpe: merge-pair multiple occurrences"
  '("AB" "C" "AB")
  (merge-pair (cons "A" "B") '("A" "B" "C" "A" "B")))

(test-equal "bpe: merge-pair single element"
  '("A")
  (merge-pair (cons "A" "B") '("A")))

;; count-pairs
(let ((wf (make-hash-table :test #'equal)))
  (setf (gethash '("A" "B" "C") wf) 3)
  (setf (gethash '("A" "B") wf) 2)
  (let ((pairs (count-pairs wf)))
    (test-equal "bpe: count-pairs AB weighted"
      5
      (gethash (cons "A" "B") pairs 0))
    (test-equal "bpe: count-pairs BC weighted"
      3
      (gethash (cons "B" "C") pairs 0))))

;; apply-merges
(test-equal "bpe: apply-merges single merge"
  '("AB" "C")
  (apply-merges '("A" "B" "C") (list (cons "A" "B"))))

(test-equal "bpe: apply-merges chained"
  '("ABC")
  (apply-merges '("A" "B" "C") (list (cons "A" "B") (cons "AB" "C"))))

(test-equal "bpe: apply-merges no applicable merges"
  '("X" "Y")
  (apply-merges '("X" "Y") (list (cons "A" "B"))))

;; train-bpe
(test-equal "bpe: train-bpe empty input"
  nil
  (train-bpe nil 10))

(test-equal "bpe: train-bpe single-char tokens"
  nil
  (train-bpe '("A" "B" "C") 10))

(let* ((tokens '("AB" "AB" "AB" "CD" "CD"))
       (merges (train-bpe tokens 1)))
  (test-true "bpe: train-bpe learns most frequent pair first"
    (and merges
         (string= (caar merges) "A")
         (string= (cdar merges) "B"))))

(let* ((tokens '("DEFUN" "DEFUN" "DEFUN" "DEFVAR" "DEFVAR"))
       (merges (train-bpe tokens 10)))
  (test-true "bpe: train-bpe returns list of pairs"
    (and (listp merges)
         (every (lambda (m) (and (consp m) (stringp (car m)) (stringp (cdr m))))
                merges))))

;; save-merges / load-merges round-trip
(let* ((test-merges (list (cons "A" "B") (cons "AB" "C")))
       (test-path (merge-pathnames "test-merges-tmp.lisp" *load-truename*)))
  (save-merges test-merges test-path)
  (let ((loaded (load-merges test-path)))
    (test-equal "bpe: save/load round-trip"
      test-merges loaded))
  (delete-file test-path))

;; build-bpe-vocab and bpe-encode-token
(let ((saved-next-id *next-id*)
      (saved-merges *bpe-merges*)
      (saved-vocab *bpe-vocab*)
      (saved-unk *unk-id*))
  ;; Set up a small BPE vocabulary
  (build-bpe-vocab (list (cons "A" "B") (cons "AB" "C")))
  (test-true "bpe: build-bpe-vocab registers chars"
    (and (gethash "A" *bpe-vocab*)
         (gethash "B" *bpe-vocab*)
         (gethash "C" *bpe-vocab*)))
  (test-true "bpe: build-bpe-vocab registers merged symbols"
    (and (gethash "AB" *bpe-vocab*)
         (gethash "ABC" *bpe-vocab*)))
  (test-true "bpe: build-bpe-vocab sets unk-id"
    (and *unk-id* (gethash "<UNK>" *bpe-vocab*)))
  ;; Encoding
  (test-equal "bpe: encode mergeable token"
    (list (gethash "ABC" *bpe-vocab*))
    (bpe-encode-token "ABC"))
  (test-equal "bpe: encode single char"
    (list (gethash "A" *bpe-vocab*))
    (bpe-encode-token "A"))
  (test-equal "bpe: encode with unknown char"
    (list *unk-id*)
    (bpe-encode-token "Z"))
  (test-equal "bpe: encode empty token"
    nil
    (bpe-encode-token ""))
  ;; Restore state
  (setf *next-id* saved-next-id
        *bpe-merges* saved-merges
        *bpe-vocab* saved-vocab
        *unk-id* saved-unk))

;;; ===== Summary =====

(test-summary)
