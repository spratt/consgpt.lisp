;;; train.lisp — Train the GPT model on Common Lisp source code
;;; Usage: cat <training-files> | sbcl --script train.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))
(load (merge-pathnames "autograd.lisp" *load-truename*))
(load (merge-pathnames "model.lisp" *load-truename*))

;;; ===== Load BPE merges =====

(let ((merges-path (merge-pathnames "merges.lisp" *load-truename*)))
  (when (probe-file merges-path)
    (build-bpe-vocab (load-merges merges-path))))

;;; ===== BOS token =====

(defvar *bos-id* *next-id*)
(incf *next-id*)

;;; ===== Data loading =====

(defun read-stream (stream)
  (with-output-to-string (out)
    (loop for line = (read-line stream nil nil)
          while line
          do (write-string line out)
             (terpri out))))

(defun encode-token (tok)
  "Encode a single token string to a list of integer IDs."
  (let ((id (gethash tok *vocab*)))
    (if id
        (list id)
        (if *bpe-merges*
            (let ((ids (bpe-encode-token tok)))
              (if (some (lambda (id) (eql id *unk-id*)) ids)
                  nil
                  ids))
            nil))))

(defun encode-text (text)
  "Full tokenization pipeline: preprocess -> lex -> encode -> flat ID list."
  (let* ((cleaned (strip-comment-lines text))
         (tokens (tokenize cleaned))
         (ids nil))
    (dolist (tok tokens)
      (let ((encoded (encode-token tok)))
        (dolist (id encoded)
          (push id ids))))
    (coerce (nreverse ids) 'simple-vector)))

;;; ===== Reverse mapping for inference =====

(defvar *id-to-token* (make-hash-table))

(defun build-reverse-vocab ()
  (clrhash *id-to-token*)
  (maphash (lambda (name id) (setf (gethash id *id-to-token*) name)) *vocab*)
  (when *bpe-vocab*
    (maphash (lambda (name id) (setf (gethash id *id-to-token*) name)) *bpe-vocab*))
  (setf (gethash *bos-id* *id-to-token*) "<BOS>"))

(defun decode-ids (ids)
  "Convert list of token IDs to a string with heuristic spacing."
  (let ((tokens (mapcar (lambda (id) (gethash id *id-to-token* "<?>")) ids))
        (no-space-after '("(" "'" "`" "#'" "#(" "#\\"))
        (no-space-before '(")")))
    (with-output-to-string (out)
      (loop for (tok . rest) on tokens
            do (write-string tok out)
            when (and rest
                      (not (member tok no-space-after :test #'string=))
                      (not (member (car rest) no-space-before :test #'string=)))
            do (write-char #\Space out)))))

;;; ===== Tokenize training data =====

(format t "reading training data...~%")
(defvar *all-ids* (encode-text (read-stream *standard-input*)))
(format t "corpus: ~D token IDs~%" (length *all-ids*))

(build-reverse-vocab)

;;; ===== Initialize model =====

(init-model *next-id*)

;;; ===== Training configuration =====

(defvar *train-seq-len* 32)
(defvar *num-steps* 100)
(defvar *learning-rate* 0.001d0)
(defvar *beta1* 0.9d0)
(defvar *beta2* 0.999d0)
(defvar *eps-adam* 1.0d-8)

(defvar *adam-m*
  (make-array *num-params* :element-type 'double-float :initial-element 0.0d0))
(defvar *adam-v*
  (make-array *num-params* :element-type 'double-float :initial-element 0.0d0))

;;; ===== Batch extraction =====

(defun get-batch (step)
  "Extract a contiguous window of *train-seq-len*+1 IDs from the corpus."
  (let* ((n (length *all-ids*))
         (max-start (- n *train-seq-len* 1))
         (start (mod (* step *train-seq-len*) (max 1 max-start))))
    (subseq *all-ids* start (+ start *train-seq-len* 1))))

;;; ===== Training loop =====

(format t "training: ~D steps, seq-len ~D~%" *num-steps* *train-seq-len*)
(format t "initial loss should be ~~ ~,2F (random guessing over ~D tokens)~%"
        (log (float *vocab-size* 0.0d0)) *vocab-size*)

(dotimes (step *num-steps*)
  (let ((loss-val 0.0d0))
    (let* ((batch (get-batch step))
           (n *train-seq-len*)
           (cache-keys (make-array *n-layer* :initial-element nil))
           (cache-vals (make-array *n-layer* :initial-element nil))
           (losses
             (loop for pos-id below n
                   for token-id = (svref batch pos-id)
                   for target-id = (svref batch (1+ pos-id))
                   for logits = (gpt token-id pos-id cache-keys cache-vals)
                   for probs = (softmax logits)
                   collect (vneg (vlog (nth target-id probs)))))
           (loss (vmul (vsum losses) (/ 1.0d0 n))))
      ;; Backward
      (backward loss)
      (setf loss-val (val-data loss))
      ;; Adam update with linear LR decay
      (let ((lr-t (* *learning-rate*
                     (- 1.0d0 (/ (float step 0.0d0)
                                 (float *num-steps* 0.0d0))))))
        (dotimes (i *num-params*)
          (let* ((p (svref *params* i))
                 (g (val-grad p))
                 (mi (+ (* *beta1* (aref *adam-m* i))
                         (* (- 1.0d0 *beta1*) g)))
                 (vi (+ (* *beta2* (aref *adam-v* i))
                         (* (- 1.0d0 *beta2*) (* g g))))
                 (m-hat (/ mi (- 1.0d0 (expt *beta1*
                                              (float (1+ step) 0.0d0)))))
                 (v-hat (/ vi (- 1.0d0 (expt *beta2*
                                              (float (1+ step) 0.0d0))))))
            (setf (aref *adam-m* i) mi)
            (setf (aref *adam-v* i) vi)
            (setf (val-data p)
                  (- (val-data p)
                     (* lr-t (/ m-hat (+ (sqrt v-hat) *eps-adam*)))))
            (setf (val-grad p) 0.0d0)))))
    (format t "step ~4D / ~4D | loss ~,4F~%" (1+ step) *num-steps*
            loss-val)))

;;; ===== Inference =====

(defvar *temperature* 0.8d0)

(format t "~%--- inference ---~%")

(dotimes (sample-idx 5)
  (let ((cache-keys (make-array *n-layer* :initial-element nil))
        (cache-vals (make-array *n-layer* :initial-element nil))
        (generated nil)
        (token-id *bos-id*))
    (loop for pos-id below *block-size*
          for logits = (gpt token-id pos-id cache-keys cache-vals)
          for scaled = (mapcar (lambda (v) (vdiv v *temperature*)) logits)
          for probs = (softmax scaled)
          for weights = (mapcar #'val-data probs)
          for next-id = (weighted-choice weights)
          do (if (= next-id *bos-id*)
                 (return)
                 (progn
                   (push next-id generated)
                   (setf token-id next-id))))
    (format t "sample ~D: ~A~%"
            (1+ sample-idx)
            (decode-ids (nreverse generated)))))
