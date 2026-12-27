package com.demo.recommendation_system.service;

import com.demo.recommendation_system.model.Movie;
import com.demo.recommendation_system.model.MovieData;
import com.demo.recommendation_system.model.MovieMatch;
import jakarta.annotation.PostConstruct;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

@Service
public class MovieService {

    private final EmbeddingModel embeddingModel;
    private final JsonMapper jsonMapper;

    private final List<Movie> moviesEmbedding = new ArrayList<>();

    public MovieService(EmbeddingModel model, JsonMapper jsonMapper){
        this.embeddingModel = model;
        this.jsonMapper = jsonMapper;
    }

    @PostConstruct
    public void initializeMovies() throws IOException{

        ClassPathResource resource = new ClassPathResource("data/movies.json");

        InputStream inputStream = resource.getInputStream();

        List<MovieData> movieDataList = jsonMapper.readValue(inputStream, new TypeReference<List<MovieData>>(){});

        for (MovieData movieData: movieDataList){
            float[] embedding = embeddingModel.embed(movieData.description());

            Movie movie = new Movie(
                    movieData.title(),
                    movieData.description(),
                    embedding
            );

            moviesEmbedding.add(movie);
        }
        inputStream.close();

        System.out.println(
                moviesEmbedding.size() + " movies loaded with embeddings."
        );
        for (Movie movie: moviesEmbedding){
            System.out.println(Arrays.toString(movie.embedding()));
        }
    }

    public List<MovieMatch> search(String query){
        float[] userQueryEmbedding = embeddingModel.embed(query);

        List<MovieMatch> matches = new ArrayList<>();

        for (Movie movie: moviesEmbedding){
            double similarity = cosineSimilarity(userQueryEmbedding, movie.embedding());

            MovieMatch match = new MovieMatch(
                    movie.title(), movie.description(), similarity
            );

            matches.add(match);
        }

        sortBySimilarity(matches);
        return topKMatches(matches, 3);
    }

    public List<MovieMatch> similarMovies(String title){
        Movie selectedMovie = findMovie(title);
        List<MovieMatch> matches = new ArrayList<>();

        for (Movie movie: moviesEmbedding){
            if (movie.title().equalsIgnoreCase(title)) continue;

            double similarity = cosineSimilarity(
                    selectedMovie.embedding(), movie.embedding()
            );

            MovieMatch match = new MovieMatch(
                    movie.title(), movie.description(), similarity
            );

            matches.add(match);
        }

        sortBySimilarity(matches);
        return topKMatches(matches, 3);
    }

    private Movie findMovie(String title){
        for (Movie movie: moviesEmbedding){
            if (movie.title().equalsIgnoreCase(title)) return movie;
        }

        throw new IllegalArgumentException("Movie not found: " + title);
    }

    private double cosineSimilarity(float[] a, float[] b){
        double dotProduct = 0.0;
        double normA = 0.0, normB = 0.0;

        for (int i=0; i<a.length; i++){
            dotProduct += (a[i]*b[i]);
            normA += (a[i] * a[i]);
            normB += (b[i] * b[i]);
        }

        if (normA == 0 || normB == 0) return 0.0;

        return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
    }

    private void sortBySimilarity(List<MovieMatch> matches){
        Collections.sort(matches, (first, second) ->
                Double.compare(second.match(), first.match()));
    }

    private List<MovieMatch> topKMatches(
            List<MovieMatch> matches, int limit
    ){
        List<MovieMatch> topMatches = new ArrayList<>();

        int numberOfMatches = Math.min(limit, matches.size());

        for (int i=0; i<numberOfMatches; i++){
            topMatches.add(matches.get(i));
        }
        return topMatches;
    }
}
