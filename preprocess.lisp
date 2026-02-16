;;; preprocess.lisp — Text preprocessing for consgpt.lisp

(defun strip-comment-lines (text)
  "Remove lines where the first non-whitespace character is semicolon."
  (with-output-to-string (out)
    (with-input-from-string (in text)
      (loop for line = (read-line in nil nil)
            while line
            do (let ((trimmed (string-left-trim '(#\Space #\Tab) line)))
                 (unless (and (plusp (length trimmed))
                              (char= (char trimmed 0) #\;))
                   (write-string line out)
                   (terpri out)))))))
