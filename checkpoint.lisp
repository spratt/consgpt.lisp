;;; checkpoint.lisp — Save and load model checkpoints
;;; Depends on model.lisp

(defun save-checkpoint (path step adam-m adam-v)
  "Save model weights and optimizer state to PATH."
  (let ((keys nil))
    (maphash (lambda (k v) (declare (ignore v)) (push k keys)) *state-dict*)
    (setf keys (sort keys #'string<))
    (with-open-file (out path :direction :output :if-exists :supersede)
      (let ((*read-default-float-format* 'double-float)
            (*print-readably* t))
        ;; Step number
        (write step :stream out) (terpri out)
        ;; Hyperparameters for validation on load
        (write (list *n-embd* *n-layer* *n-head* *block-size* *vocab-size*)
               :stream out)
        (terpri out)
        ;; Weights: alist of (name matrix-of-doubles)
        (write (mapcar (lambda (key)
                         (list key
                               (mapcar (lambda (row)
                                         (mapcar #'val-data row))
                                       (gethash key *state-dict*))))
                       keys)
               :stream out)
        (terpri out)
        ;; Adam first moment
        (write (coerce adam-m 'list) :stream out) (terpri out)
        ;; Adam second moment
        (write (coerce adam-v 'list) :stream out) (terpri out))))
  (format t "checkpoint saved: step ~D~%" step))

(defun load-checkpoint (path)
  "Load checkpoint from PATH. Returns (values step adam-m adam-v) or NIL."
  (when (probe-file path)
    (with-open-file (in path :direction :input)
      (let* ((*read-default-float-format* 'double-float)
             (step (read in))
             (config (read in))
             (weights-alist (read in))
             (adam-m-list (read in))
             (adam-v-list (read in)))
        ;; Validate config matches current model
        (destructuring-bind (e l h b v) config
          (unless (and (= e *n-embd*) (= l *n-layer*) (= h *n-head*)
                       (= b *block-size*) (= v *vocab-size*))
            (error "Checkpoint config mismatch: expected (~D ~D ~D ~D ~D), got ~S"
                   *n-embd* *n-layer* *n-head* *block-size* *vocab-size* config)))
        ;; Restore weights
        (dolist (entry weights-alist)
          (let ((key (first entry))
                (matrix-data (second entry)))
            (let ((matrix (gethash key *state-dict*)))
              (when matrix
                (loop for row in matrix
                      for row-data in matrix-data
                      do (loop for v in row
                               for d in row-data
                               do (setf (val-data v) (float d 0.0d0))))))))
        (values step
                (make-array (length adam-m-list)
                            :element-type 'double-float
                            :initial-contents
                            (mapcar (lambda (x) (float x 0.0d0)) adam-m-list))
                (make-array (length adam-v-list)
                            :element-type 'double-float
                            :initial-contents
                            (mapcar (lambda (x) (float x 0.0d0)) adam-v-list)))))))
