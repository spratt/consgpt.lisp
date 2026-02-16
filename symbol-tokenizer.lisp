;;; symbol-tokenizer.lisp — Symbol-level tokenizer for consgpt.lisp
;;; Usage: sbcl --script symbol-tokenizer.lisp <input-file>
;;;
;;; Assigns integer IDs to known CL symbols, syntax tokens, and keywords.
;;; Unknown tokens (user-defined names, numbers, strings) are emitted as-is
;;; for a future BPE pass.

;;; ===== Vocabulary =====

(defvar *vocab* (make-hash-table :test #'equal))
(defvar *next-id* 0)

(defun reg (name)
  (unless (gethash name *vocab*)
    (setf (gethash name *vocab*) *next-id*)
    (incf *next-id*)))

(defun reg-all (names)
  (dolist (n names) (reg n)))

;; --- Syntax tokens ---
(reg-all '("(" ")" "'" "`" "," ",@" "." "#'" "#\\" "#("))

;; --- CL standard symbols (from microgpt.lisp) ---
(reg-all '(
  ;; Defining forms
  "DEFVAR" "DEFUN" "DEFSTRUCT"
  ;; Binding forms
  "LET" "LET*" "LABELS" "FLET" "LAMBDA"
  ;; Control flow
  "IF" "WHEN" "UNLESS" "PROGN" "COND"
  ;; Iteration
  "DOTIMES" "DOLIST" "LOOP"
  ;; Assignment
  "SETF" "INCF" "PUSH"
  ;; Declarations
  "DECLARE" "IGNORE"
  ;; Other macros
  "DESTRUCTURING-BIND" "WITH-OPEN-FILE" "AND" "OR" "NOT"
  ;; Sequence functions
  "REDUCE" "MAPCAR" "REMOVE-DUPLICATES" "SORT" "COERCE"
  "LENGTH" "NTH" "SUBSEQ" "APPEND" "LIST" "CONS"
  "NCONC" "NREVERSE"
  ;; Array functions
  "MAKE-ARRAY" "SVREF" "AREF"
  ;; Hash table functions
  "MAKE-HASH-TABLE" "GETHASH" "MAPHASH"
  ;; String / char / IO
  "CONCATENATE" "FORMAT" "STRING-TRIM" "READ-LINE" "CHAR<"
  ;; Type coercion
  "FLOAT" "DOUBLE-FLOAT" "SIMPLE-VECTOR" "STRING"
  ;; Arithmetic
  "+" "-" "*" "/" "=" ">=" ">" "<" "/=" "1+" "1-"
  "MIN" "MAX" "MOD" "EXPT" "SQRT" "LOG" "EXP" "COS"
  ;; Predicates
  "ZEROP" "PLUSP" "NULL" "EQ" "EQUAL"
  ;; Misc
  "ROTATEF" "LOGAND" "RETURN"
  ;; Constants
  "T" "NIL" "PI"))

;; --- LOOP keywords (not CL symbols, but fixed vocabulary in LOOP) ---
(reg-all '(
  "FOR" "FROM" "DOWNTO" "TO" "IN" "ACROSS" "BELOW"
  "REPEAT" "COLLECT" "DO" "FINALLY" "MAXIMIZE"
  "WHILE" "SUMMING" "BY"))

;; --- Common keywords (from microgpt.lisp) ---
(reg-all '(
  ":CONSTRUCTOR" ":DATA" ":GRAD" ":CHILDREN" ":LOCAL-GRADS"
  ":TYPE" ":TEST" ":INITIAL-VALUE" ":INITIAL-ELEMENT"
  ":ELEMENT-TYPE" ":DIRECTION" ":INPUT"))

;; --- Character names (after #\) ---
(reg-all '("SPACE" "TAB" "NEWLINE"))
;; RETURN is already registered as a CL symbol

;;; ===== Preprocessing =====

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

;;; ===== Lexer =====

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

;;; ===== Main =====

(defun read-file (path)
  (with-open-file (s path :direction :input)
    (let* ((len (file-length s))
           (buf (make-string len)))
      (subseq buf 0 (read-sequence buf s)))))

(let* ((path (or (second sb-ext:*posix-argv*)
                 (progn
                   (format *error-output*
                           "Usage: sbcl --script symbol-tokenizer.lisp <file>~%")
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
