;;; train.lisp — Train the GPT model on Common Lisp source code
;;; Usage: cat <training-files> | sbcl --dynamic-space-size 16384 --script train.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))
(load (merge-pathnames "autograd.lisp" *load-truename*))
(load (merge-pathnames "model.lisp" *load-truename*))
(load (merge-pathnames "checkpoint.lisp" *load-truename*))

;;; ===== Load BPE merges =====

(let ((merges-path (merge-pathnames "bpe-cache.sexp" *load-truename*)))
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

;;; ===== Tokenize training data =====

(format t "reading training data...~%")
(defvar *all-ids* (encode-text (read-stream *standard-input*)))
(format t "corpus: ~D token IDs~%" (length *all-ids*))

;;; ===== Initialize model =====

(init-model *next-id*)

;;; ===== Training configuration =====

(defvar *train-seq-len* 32)
(defvar *num-steps* 100)
(defvar *learning-rate* 0.001d0)
(defvar *beta1* 0.9d0)
(defvar *beta2* 0.999d0)
(defvar *eps-adam* 1.0d-8)
(defvar *checkpoint-interval* 10)

(defvar *adam-m*
  (make-array *num-params* :element-type 'double-float :initial-element 0.0d0))
(defvar *adam-v*
  (make-array *num-params* :element-type 'double-float :initial-element 0.0d0))

;;; ===== Load checkpoint if available =====

(defvar *start-step* 0)
(defvar *checkpoint-path*
  (merge-pathnames "model-cache.sexp" *load-truename*))

(multiple-value-bind (saved-step loaded-m loaded-v)
    (load-checkpoint *checkpoint-path*)
  (when saved-step
    (format t "resuming from checkpoint: step ~D~%" saved-step)
    (setf *start-step* saved-step)
    (setf *adam-m* loaded-m)
    (setf *adam-v* loaded-v)))

;;; ===== Batch extraction =====

(defun get-batch (step)
  "Extract a contiguous window of *train-seq-len*+1 IDs from the corpus."
  (let* ((n (length *all-ids*))
         (max-start (- n *train-seq-len* 1))
         (start (mod (* step *train-seq-len*) (max 1 max-start))))
    (subseq *all-ids* start (+ start *train-seq-len* 1))))

;;; ===== Training loop =====

(defvar *total-steps* (+ *start-step* *num-steps*))

(format t "training: ~D steps (~D to ~D), seq-len ~D~%"
        *num-steps* (1+ *start-step*) *total-steps* *train-seq-len*)
(when (zerop *start-step*)
  (format t "initial loss should be ~~ ~,2F (random guessing over ~D tokens)~%"
          (log (float *vocab-size* 0.0d0)) *vocab-size*))

(dotimes (i *num-steps*)
  (let ((step (+ *start-step* i))
        (loss-val 0.0d0))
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
      ;; Adam update with linear LR decay (relative to this run)
      (let ((lr-t (* *learning-rate*
                     (- 1.0d0 (/ (float i 0.0d0)
                                 (float *num-steps* 0.0d0))))))
        (dotimes (j *num-params*)
          (let* ((p (svref *params* j))
                 (g (val-grad p))
                 (mi (+ (* *beta1* (aref *adam-m* j))
                         (* (- 1.0d0 *beta1*) g)))
                 (vi (+ (* *beta2* (aref *adam-v* j))
                         (* (- 1.0d0 *beta2*) (* g g))))
                 ;; Bias correction uses absolute step count
                 (m-hat (/ mi (- 1.0d0 (expt *beta1*
                                              (float (1+ step) 0.0d0)))))
                 (v-hat (/ vi (- 1.0d0 (expt *beta2*
                                              (float (1+ step) 0.0d0))))))
            (setf (aref *adam-m* j) mi)
            (setf (aref *adam-v* j) vi)
            (setf (val-data p)
                  (- (val-data p)
                     (* lr-t (/ m-hat (+ (sqrt v-hat) *eps-adam*)))))
            (setf (val-grad p) 0.0d0)))))
    (format t "step ~4D / ~4D | loss ~,4F~%" (1+ step) *total-steps* loss-val)
    (when (zerop (mod (1+ i) *checkpoint-interval*))
      (save-checkpoint *checkpoint-path* (1+ step) *adam-m* *adam-v*))))

;; Save final checkpoint if not already saved at the last interval
(unless (zerop (mod *num-steps* *checkpoint-interval*))
  (save-checkpoint *checkpoint-path* *total-steps* *adam-m* *adam-v*))
