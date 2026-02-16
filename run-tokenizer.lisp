;;; run-tokenizer.lisp — CLI for the symbol-level tokenizer
;;; Usage: sbcl --script run-tokenizer.lisp <input-file>

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))

(defun read-file (path)
  (with-open-file (s path :direction :input)
    (let* ((len (file-length s))
           (buf (make-string len)))
      (subseq buf 0 (read-sequence buf s)))))

(let* ((path (or (second sb-ext:*posix-argv*)
                 (progn
                   (format *error-output*
                           "Usage: sbcl --script run-tokenizer.lisp <file>~%")
                   (sb-ext:exit :code 1))))
       (text (read-file path))
       (cleaned (strip-comment-lines text))
       (tokens (tokenize cleaned))
       (n-known 0)
       (n-unknown 0)
       (unknowns (make-hash-table :test #'equal)))
  ;; Emit token stream
  (dolist (tok tokens)
    (let ((id (gethash tok *vocab*)))
      (if id
          (progn (format t "~4D  ~A~%" id tok)
                 (incf n-known))
          (progn (format t "   ?  ~A~%" tok)
                 (incf n-unknown)
                 (incf (gethash tok unknowns 0))))))
  ;; Summary
  (format t "~%--- summary ---~%")
  (format t "vocabulary size: ~D~%" *next-id*)
  (format t "total tokens:    ~D~%" (+ n-known n-unknown))
  (format t "known:           ~D (~,1F%)~%"
          n-known (* 100.0d0 (/ n-known (max 1 (+ n-known n-unknown)))))
  (format t "unknown:         ~D (~,1F%)~%"
          n-unknown (* 100.0d0 (/ n-unknown (max 1 (+ n-known n-unknown)))))
  ;; Unknown token frequency table
  (format t "~%--- unknown tokens (by frequency) ---~%")
  (let ((sorted nil))
    (maphash (lambda (k v) (push (cons v k) sorted)) unknowns)
    (setf sorted (sort sorted #'> :key #'car))
    (dolist (pair sorted)
      (format t "~4D  ~A~%" (car pair) (cdr pair)))))
