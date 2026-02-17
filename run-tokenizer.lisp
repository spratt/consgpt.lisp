;;; run-tokenizer.lisp — CLI for the symbol-level tokenizer
;;; Usage: cat <input-file> | sbcl --script run-tokenizer.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))

;;; Load BPE merges if available
(let ((merges-path (merge-pathnames "bpe-cache.sexp" *load-truename*)))
  (when (probe-file merges-path)
    (build-bpe-vocab (load-merges merges-path))))

(defun read-stream (stream)
  (with-output-to-string (out)
    (loop for line = (read-line stream nil nil)
          while line
          do (write-string line out)
             (terpri out))))

(let* ((text (read-stream *standard-input*))
       (cleaned (strip-comment-lines text))
       (tokens (tokenize cleaned))
       (n-known 0)
       (n-bpe 0)
       (n-unknown 0)
       (unknowns (make-hash-table :test #'equal))
       (total 0))
  ;; Emit token stream
  (dolist (tok tokens)
    (incf total)
    (let ((id (gethash tok *vocab*)))
      (if id
          (progn (format t "~4D  ~A~%" id tok)
                 (incf n-known))
          ;; Unknown to Pass 1 — try BPE
          (if *bpe-merges*
              (let ((bpe-ids (bpe-encode-token tok)))
                (if (some (lambda (id) (eql id *unk-id*)) bpe-ids)
                    ;; BPE couldn't fully encode
                    (progn (format t "   ?  ~A~%" tok)
                           (incf n-unknown)
                           (incf (gethash tok unknowns 0)))
                    ;; BPE fully encoded
                    (progn (format t " BPE  ~A  -> ~{~D~^ ~}~%" tok bpe-ids)
                           (incf n-bpe))))
              ;; No BPE available
              (progn (format t "   ?  ~A~%" tok)
                     (incf n-unknown)
                     (incf (gethash tok unknowns 0)))))))
  ;; Summary
  (format t "~%--- summary ---~%")
  (format t "vocabulary size: ~D~%" *next-id*)
  (format t "total tokens:    ~D~%" total)
  (format t "known (Pass 1):  ~D (~,1F%)~%"
          n-known (* 100.0d0 (/ n-known (max 1 total))))
  (when *bpe-merges*
    (format t "known (BPE):     ~D (~,1F%)~%"
            n-bpe (* 100.0d0 (/ n-bpe (max 1 total)))))
  (format t "unknown:         ~D (~,1F%)~%"
          n-unknown (* 100.0d0 (/ n-unknown (max 1 total))))
  ;; Unknown token frequency table
  (when (plusp (hash-table-count unknowns))
    (format t "~%--- unknown tokens (by frequency) ---~%")
    (let ((sorted nil))
      (maphash (lambda (k v) (push (cons v k) sorted)) unknowns)
      (setf sorted (sort sorted #'> :key #'car))
      (dolist (pair sorted)
        (format t "~4D  ~A~%" (car pair) (cdr pair))))))
