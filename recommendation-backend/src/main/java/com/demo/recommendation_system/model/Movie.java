package com.demo.recommendation_system.model;

public record Movie(
        String title,
        String description,
        float[] embedding
){}
