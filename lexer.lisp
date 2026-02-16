;;; lexer.lisp — Generic Common Lisp lexer for consgpt.lisp

(defun whitespace-p (ch)
  (member ch '(#\Space #\Tab #\Newline #\Return)))

(defun terminating-p (ch)
  "Characters that terminate a symbol or number token."
  (or (whitespace-p ch)
      (member ch '(#\( #\) #\' #\` #\, #\" #\;))))

(defun tokenize (text)
  "Tokenize TEXT into a list of token strings."
  (let ((tokens nil)
        (pos 0)
        (len (length text)))
    (labels
      ((peek ()
         (when (< pos len) (char text pos)))
       (advance ()
         (prog1 (char text pos) (incf pos)))
       (skip-ws ()
         (loop while (and (< pos len) (whitespace-p (peek)))
               do (advance)))
       (read-atom ()
         (let ((start pos))
           (loop while (and (< pos len)
                            (not (terminating-p (peek))))
                 do (advance))
           (string-upcase (subseq text start pos))))
       (read-string ()
         (let ((start pos))
           (advance)
           (loop (when (>= pos len) (return))
                 (let ((c (advance)))
                   (cond
                     ((char= c #\\) (when (< pos len) (advance)))
                     ((char= c #\") (return)))))
           (subseq text start pos)))
       (next-token ()
         (skip-ws)
         (when (>= pos len) (return-from next-token nil))
         (let ((ch (peek)))
           (cond
             ;; Inline comment — skip to end of line
             ((char= ch #\;)
              (loop while (and (< pos len)
                               (not (member (peek) '(#\Newline #\Return))))
                    do (advance))
              (next-token))
             ;; Parens
             ((char= ch #\() (advance) "(")
             ((char= ch #\)) (advance) ")")
             ;; Quote
             ((char= ch #\') (advance) "'")
             ;; Backquote
             ((char= ch #\`) (advance) "`")
             ;; Comma, maybe ,@
             ((char= ch #\,)
              (advance)
              (if (and (peek) (char= (peek) #\@))
                  (progn (advance) ",@")
                  ","))
             ;; String literal
             ((char= ch #\") (read-string))
             ;; Dispatch #
             ((char= ch #\#)
              (advance)
              (let ((next (peek)))
                (cond
                  ((null next) "#")
                  ;; #'
                  ((char= next #\')
                   (advance) "#'")
                  ;; #(
                  ((char= next #\()
                   (advance) "#(")
                  ;; #\
                  ((char= next #\\)
                   (advance) "#\\")
                  ;; #|...|# block comment — skip
                  ((char= next #\|)
                   (advance)
                   (let ((depth 1))
                     (loop while (and (< pos len) (plusp depth))
                           for c = (advance)
                           do (cond
                                ((and (char= c #\|)
                                      (peek) (char= (peek) #\#))
                                 (advance) (decf depth))
                                ((and (char= c #\#)
                                      (peek) (char= (peek) #\|))
                                 (advance) (incf depth)))))
                   (next-token))
                  ;; #x #b #o — radix number literal
                  ((member next '(#\x #\X #\b #\B #\o #\O))
                   (let ((start (1- pos)))
                     (advance)
                     (loop while (and (< pos len)
                                      (not (terminating-p (peek))))
                           do (advance))
                     (string-upcase (subseq text start pos))))
                  ;; Other dispatch — read as atom
                  (t
                   (let ((start (1- pos)))
                     (loop while (and (< pos len)
                                      (not (terminating-p (peek))))
                           do (advance))
                     (string-upcase (subseq text start pos)))))))
             ;; Atom: symbol, number, or keyword
             (t (read-atom))))))
      (loop for tok = (next-token)
            while tok
            do (push tok tokens))
      (nreverse tokens))))
