;;; train-bpe.lisp — Train BPE merges from CL source code
;;; Usage: cat <training-files> | sbcl --script train-bpe.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))

(defun read-stream (stream)
  (with-output-to-string (out)
    (loop for line = (read-line stream nil nil)
          while line
          do (write-string line out)
             (terpri out))))

(let* ((num-merges 300)
       (output-file (merge-pathnames "bpe-cache.sexp" *load-truename*))
       (text (read-stream *standard-input*))
       (cleaned (strip-comment-lines text))
       (tokens (tokenize cleaned))
       (unknown-tokens (remove-if (lambda (tok) (gethash tok *vocab*)) tokens))
       (merges (train-bpe unknown-tokens num-merges)))
  ;; Save merges
  (save-merges merges output-file)
  ;; Build vocab so we can report stats
  (build-bpe-vocab merges)
  ;; Report
  (format t "--- BPE training complete ---~%")
  (format t "total tokens in corpus:  ~D~%" (length tokens))
  (format t "unknown tokens (Pass 1): ~D~%" (length unknown-tokens))
  (format t "unique unknown tokens:   ~D~%"
          (let ((ht (make-hash-table :test #'equal)))
            (dolist (tok unknown-tokens (hash-table-count ht))
              (setf (gethash tok ht) t))))
  (format t "merges learned:          ~D~%" (length merges))
  (format t "BPE vocab size:          ~D~%" (hash-table-count *bpe-vocab*))
  (format t "total vocab (*next-id*): ~D~%" *next-id*)
  (format t "merges written to:       ~A~%" output-file)
  ;; Show BPE coverage of unknown tokens
  (let ((covered 0) (uncovered 0))
    (dolist (tok unknown-tokens)
      (let ((ids (bpe-encode-token tok)))
        (if (some (lambda (id) (eql id *unk-id*)) ids)
            (incf uncovered)
            (incf covered))))
    (format t "BPE coverage of unknown: ~D/~D (~,1F%)~%"
            covered (+ covered uncovered)
            (* 100.0d0 (/ covered (max 1 (+ covered uncovered)))))))
